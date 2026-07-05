import csv
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

try:
    from peft import LoraConfig, TaskType, get_peft_model
except ImportError:  # pragma: no cover
    LoraConfig = None
    TaskType = None
    get_peft_model = None


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[2]

ALL_ACTIONS = [
    "apply_patch",
    "ask_user",
    "edit_file",
    "glob_pattern",
    "grep_search",
    "lint_or_typecheck",
    "list_directory",
    "plan_task",
    "read_file",
    "respond_only",
    "run_bash",
    "run_tests",
    "web_search",
    "write_file",
]


@dataclass
class SeqClsConfig:
    experiment_id: str
    description: str
    model_path: str
    text_mode: str = "rich_v2"
    local_files_only: bool = True
    max_length: int = 256
    epochs: int = 2
    batch_size: int = 32
    grad_accum_steps: int = 1
    learning_rate: float = 3e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    max_train_samples: int = 24000
    max_val_samples: int = 6000
    loss: str = "weighted_ce"
    focal_gamma: float = 1.5
    class_weight_power: float = 0.5
    seed: int = 42
    amp_dtype: str = "fp16"
    gradient_checkpointing: bool = False
    use_lora: bool = False
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = None
    max_train_seconds: int = 1740
    save_val_probs: bool = False
    fold_index: int = 0
    use_fgm: bool = False
    fgm_epsilon: float = 1.0
    fgm_start_epoch: int = 1


class FGM:
    """Fast Gradient Method adversarial perturbation on the word embedding matrix.

    Gradient direction is scale-invariant, so it works unchanged under AMP GradScaler.
    """

    def __init__(self, model, epsilon: float = 1.0, target: str = "word_embeddings"):
        self.model = model
        self.epsilon = epsilon
        self.target = target
        self.backup = {}

    def attack(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad and self.target in name and param.grad is not None:
                self.backup[name] = param.data.clone()
                norm = torch.norm(param.grad)
                if norm != 0 and not torch.isnan(norm):
                    param.data.add_(self.epsilon * param.grad / norm)

    def restore(self):
        for name, param in self.model.named_parameters():
            if name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


class EncodedDataset(Dataset):
    def __init__(self, encodings: Dict[str, List[List[int]]], labels: List[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for slm26 GPU experiments.")
    return torch.device("cuda:0")


def safe_text(value) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def read_labels(data_dir: Path) -> Dict[str, str]:
    with (data_dir / "train_labels.csv").open(newline="", encoding="utf-8") as f:
        return {row["id"]: row["action"] for row in csv.DictReader(f)}


def bucket_int(value: int, bins: Iterable[int]) -> str:
    last = None
    for bound in bins:
        last = bound
        if value <= bound:
            return f"le_{bound}"
    return "gt_" + str(last)


def meta_tokens(obj: Dict) -> str:
    meta = obj.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    lang_mix = ws.get("language_mix", {}) or {}
    open_files = ws.get("open_files", []) or []

    parts = [
        f"user_tier={safe_text(meta.get('user_tier', 'unknown'))}",
        f"language_pref={safe_text(meta.get('language_pref', 'unknown'))}",
        f"ci={safe_text(ws.get('last_ci_status', 'none'))}",
        f"git_dirty={int(bool(ws.get('git_dirty', False)))}",
        f"turn={bucket_int(int(meta.get('turn_index', 0) or 0), [2, 5, 10, 20])}",
        f"elapsed={bucket_int(int(meta.get('elapsed_session_sec', 0) or 0), [120, 300, 600, 1200])}",
        f"budget={bucket_int(int(meta.get('budget_tokens_remaining', 0) or 0), [25000, 75000, 125000, 175000])}",
        f"loc={bucket_int(int(ws.get('loc', 0) or 0), [2000, 10000, 30000, 80000])}",
    ]
    if open_files:
        suffixes = [Path(f).suffix.lower() or Path(f).name.lower() for f in open_files[:8]]
        parts.append("open_files=" + " ".join(suffixes))
    if lang_mix:
        parts.append("language_mix=" + " ".join(sorted(lang_mix.keys())[:8]))
    return " ".join(parts)


def history_text(obj: Dict, last_n: int = 6) -> str:
    parts: List[str] = []
    for item in (obj.get("history", []) or [])[-last_n:]:
        role = item.get("role", "")
        if role == "user":
            parts.append("prev_user: " + safe_text(item.get("content", "")))
        elif role == "assistant_action":
            args = item.get("args", {}) or {}
            arg_bits = []
            if isinstance(args, dict):
                for key in ("path", "scope", "pattern", "cmd", "command", "query"):
                    if key in args:
                        arg_bits.append(f"{key}={safe_text(args.get(key, ''))}")
            parts.append(
                "prev_action: "
                + safe_text(item.get("name", ""))
                + " args: "
                + " ".join(arg_bits)
                + " result: "
                + safe_text(item.get("result_summary", ""))
            )
    return " ".join(parts)


def trajectory_text(obj: Dict) -> str:
    actions = [
        safe_text(item.get("name", ""))
        for item in (obj.get("history", []) or [])
        if item.get("role") == "assistant_action"
    ]
    return "action_trajectory: " + " ".join(actions) if actions else "action_trajectory: none"


def recent_history_text(obj: Dict, last_n: int = 6) -> str:
    """Most-recent-first history so truncation drops the oldest context, not the newest."""
    parts: List[str] = []
    for item in reversed((obj.get("history", []) or [])[-last_n:]):
        role = item.get("role", "")
        if role == "user":
            parts.append("prev_user: " + safe_text(item.get("content", "")))
        elif role == "assistant_action":
            args = item.get("args", {}) or {}
            arg_bits = []
            if isinstance(args, dict):
                for key in ("path", "scope", "pattern", "cmd", "command", "query"):
                    if key in args:
                        arg_bits.append(f"{key}={safe_text(args.get(key, ''))}")
            parts.append(
                "prev_action: "
                + safe_text(item.get("name", ""))
                + " args: "
                + " ".join(arg_bits)
                + " result: "
                + safe_text(item.get("result_summary", ""))
            )
    return " ".join(parts)


def build_text(obj: Dict, mode: str) -> str:
    prompt = "current_prompt: " + safe_text(obj.get("current_prompt", ""))
    if mode == "prompt":
        return prompt
    if mode == "rich_v2":
        return " ".join([meta_tokens(obj), trajectory_text(obj), history_text(obj, 6), prompt]).strip()
    if mode == "rich_v3":
        return " ".join([meta_tokens(obj), trajectory_text(obj), history_text(obj, 10), prompt]).strip()
    if mode == "rich_v4":
        # Prompt first: with right-side truncation the current prompt always survives,
        # then trajectory/meta, then most-recent-first history fills the remainder.
        return " ".join([prompt, trajectory_text(obj), meta_tokens(obj), recent_history_text(obj, 8)]).strip()
    if mode == "rich_v5":
        # rich_v4 with the full history (sessions max out at 12 items; v4's cap of 8
        # silently dropped the oldest turns for a quarter of rows).
        return " ".join([prompt, trajectory_text(obj), meta_tokens(obj), recent_history_text(obj, 12)]).strip()
    if mode == "instruction_v1":
        return (
            "Classify the next assistant tool/action into one of: "
            + ", ".join(ALL_ACTIONS)
            + ". "
            + " ".join([meta_tokens(obj), trajectory_text(obj), history_text(obj, 6), prompt]).strip()
        )
    raise ValueError(f"Unknown text_mode: {mode}")


def load_examples(data_dir: Path, cfg: SeqClsConfig) -> Tuple[List[str], List[int]]:
    label_map = read_labels(data_dir)
    label_to_id = {label: idx for idx, label in enumerate(ALL_ACTIONS)}
    texts: List[str] = []
    labels: List[int] = []
    with (data_dir / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            sample_id = safe_text(obj.get("id", ""))
            action = label_map.get(sample_id)
            if action is None:
                continue
            texts.append(build_text(obj, cfg.text_mode))
            labels.append(label_to_id[action])
    return texts, labels


def stratified_cap(indices: np.ndarray, labels: np.ndarray, cap: int, seed: int) -> np.ndarray:
    if cap <= 0 or len(indices) <= cap:
        return indices
    kept, _ = train_test_split(indices, train_size=cap, random_state=seed, stratify=labels[indices])
    return np.asarray(sorted(int(i) for i in kept), dtype=np.int64)


def class_weights(labels: List[int], device: torch.device, power: float) -> torch.Tensor:
    counts = np.bincount(np.asarray(labels), minlength=len(ALL_ACTIONS)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = (len(labels) / (len(ALL_ACTIONS) * counts)) ** power
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def compute_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor, cfg: SeqClsConfig) -> torch.Tensor:
    if cfg.loss == "ce":
        return F.cross_entropy(logits, labels)
    if cfg.loss == "weighted_ce":
        return F.cross_entropy(logits, labels, weight=weights)
    if cfg.loss == "focal":
        ce = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce)
        return (weights[labels] * ((1.0 - pt) ** cfg.focal_gamma) * ce).mean()
    raise ValueError(f"Unknown loss: {cfg.loss}")


def amp_dtype(name: str):
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported amp dtype: {name}")


def make_schedule(optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device, cfg: SeqClsConfig) -> Tuple[float, Dict, np.ndarray]:
    model.eval()
    preds: List[int] = []
    golds: List[int] = []
    prob_chunks: List[np.ndarray] = []
    dtype = amp_dtype(cfg.amp_dtype)
    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = model(**batch).logits
        prob_chunks.append(torch.softmax(logits.float(), dim=-1).detach().cpu().numpy())
        preds.extend(torch.argmax(logits, dim=-1).detach().cpu().tolist())
        golds.extend(labels.detach().cpu().tolist())

    macro = float(f1_score(golds, preds, average="macro", zero_division=0))
    report = classification_report(
        golds,
        preds,
        labels=list(range(len(ALL_ACTIONS))),
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    return macro, report, np.concatenate(prob_chunks, axis=0)


def load_config(path: Path) -> SeqClsConfig:
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return SeqClsConfig(**raw)


def maybe_apply_lora(model, cfg: SeqClsConfig):
    if not cfg.use_lora:
        return model
    if get_peft_model is None:
        raise RuntimeError("peft is not installed.")
    target_modules = cfg.lora_target_modules or ["q_proj", "v_proj"]
    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def run_from_config(config_path: str) -> Dict:
    config_path = Path(config_path).resolve()
    cfg = load_config(config_path)
    out_dir = config_path.parent
    metrics_path = out_dir / "metrics.json"
    data_dir = ROOT / "data"
    model_path = Path(cfg.model_path)
    if not model_path.is_absolute():
        model_path = ROOT / model_path

    seed_everything(cfg.seed)
    device = require_cuda()
    start = time.time()
    print(f"[{cfg.experiment_id}] device={torch.cuda.get_device_name(0)}")
    print(f"[{cfg.experiment_id}] {cfg.description}")

    texts, labels = load_examples(data_dir, cfg)
    labels_np = np.asarray(labels)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
    all_splits = list(skf.split(np.zeros(len(labels_np)), labels_np))
    base_train_idx, base_val_idx = all_splits[cfg.fold_index]
    train_idx = stratified_cap(np.asarray(base_train_idx, dtype=np.int64), labels_np, cfg.max_train_samples, cfg.seed)
    val_idx = stratified_cap(np.asarray(base_val_idx, dtype=np.int64), labels_np, cfg.max_val_samples, cfg.seed + 1)
    train_texts = [texts[i] for i in train_idx]
    val_texts = [texts[i] for i in val_idx]
    train_labels = [int(labels_np[i]) for i in train_idx]
    val_labels = [int(labels_np[i]) for i in val_idx]

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=cfg.local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token

    print(f"[{cfg.experiment_id}] tokenizing train={len(train_labels)} val={len(val_labels)}")
    train_enc = tokenizer(train_texts, max_length=cfg.max_length, truncation=True, padding=False)
    val_enc = tokenizer(val_texts, max_length=cfg.max_length, truncation=True, padding=False)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    train_loader = DataLoader(
        EncodedDataset(train_enc, train_labels),
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collator,
        pin_memory=True,
    )
    val_loader = DataLoader(
        EncodedDataset(val_enc, val_labels),
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
    )

    id_to_label = {idx: label for idx, label in enumerate(ALL_ACTIONS)}
    label_to_id = {label: idx for idx, label in id_to_label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=len(ALL_ACTIONS),
        id2label=id_to_label,
        label2id=label_to_id,
        local_files_only=cfg.local_files_only,
    )
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model = maybe_apply_lora(model, cfg)
    model.to(device)

    weights = class_weights(train_labels, device, cfg.class_weight_power)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum_steps)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    scheduler = make_schedule(optimizer, total_steps, int(total_steps * cfg.warmup_ratio))
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp_dtype == "fp16"))
    dtype = amp_dtype(cfg.amp_dtype)

    history: List[Dict] = []
    best_macro = -1.0
    global_step = 0
    time_limited = False
    fgm = FGM(model, epsilon=cfg.fgm_epsilon) if cfg.use_fgm else None
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            labels_tensor = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = model(**batch).logits
                loss = compute_loss(logits, labels_tensor, weights, cfg) / cfg.grad_accum_steps

            scaler.scale(loss).backward()
            running_loss += float(loss.detach().cpu()) * cfg.grad_accum_steps
            if fgm is not None and epoch >= cfg.fgm_start_epoch:
                fgm.attack()
                with torch.amp.autocast("cuda", dtype=dtype):
                    adv_logits = model(**batch).logits
                    adv_loss = compute_loss(adv_logits, labels_tensor, weights, cfg) / cfg.grad_accum_steps
                scaler.scale(adv_loss).backward()
                fgm.restore()
            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            if time.time() - start > cfg.max_train_seconds:
                time_limited = True
                print(f"[{cfg.experiment_id}] max_train_seconds reached; evaluating partial model.")
                break

        macro, report, val_probs = evaluate(model, val_loader, device, cfg)
        if cfg.save_val_probs and macro > best_macro:
            np.save(out_dir / "val_probs.npy", val_probs)
            np.save(out_dir / "val_idx.npy", val_idx)
        best_macro = max(best_macro, macro)
        summary = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, step),
            "macro_f1": macro,
            "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
            "elapsed_sec": round(time.time() - start, 2),
            "global_step": global_step,
        }
        history.append(summary)
        print(f"[{cfg.experiment_id}] epoch={epoch} loss={summary['train_loss']:.4f} macro_f1={macro:.4f} elapsed={summary['elapsed_sec']}s")
        if time_limited:
            break

    result = {
        "experiment_id": cfg.experiment_id,
        "description": cfg.description,
        "model_path": str(model_path),
        "model_local_size_mb": round(sum(p.stat().st_size for p in model_path.rglob("*") if p.is_file()) / 1024 / 1024, 1),
        "text_mode": cfg.text_mode,
        "train_samples": len(train_labels),
        "val_samples": len(val_labels),
        "epochs_configured": cfg.epochs,
        "batch_size": cfg.batch_size,
        "grad_accum_steps": cfg.grad_accum_steps,
        "learning_rate": cfg.learning_rate,
        "loss": cfg.loss,
        "use_lora": cfg.use_lora,
        "time_limited": time_limited,
        "best_macro_f1": best_macro,
        "history": history,
        "elapsed_sec": round(time.time() - start, 2),
    }
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[{cfg.experiment_id}] saved {metrics_path}")
    return result
