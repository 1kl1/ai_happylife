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
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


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
class ExperimentConfig:
    experiment_id: str
    description: str
    text_mode: str
    model_name: str = "bert-base-uncased"
    local_files_only: bool = True
    max_length: int = 256
    epochs: int = 1
    batch_size: int = 24
    grad_accum_steps: int = 1
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06
    val_size: float = 0.2
    max_train_samples: int = 12000
    max_val_samples: int = 3000
    loss: str = "weighted_ce"
    focal_gamma: float = 2.0
    seed: int = 42
    amp_dtype: str = "fp16"
    gradient_checkpointing: bool = False


class EncodedDataset(Dataset):
    def __init__(self, encodings: List[Dict[str, List[int]]], labels: List[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        item = dict(self.encodings[idx])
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
        raise RuntimeError("CUDA is required for cuda25 experiments; refusing CPU-bound run.")
    return torch.device("cuda:0")


def read_labels(labels_path: Path) -> Dict[str, str]:
    with labels_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return {row["id"]: row["action"] for row in reader}


def safe_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def bucket_int(value: int, bins: Iterable[int]) -> str:
    for bound in bins:
        if value <= bound:
            return f"le_{bound}"
    return "gt_" + str(list(bins)[-1])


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
        parts.append("open_files=" + " ".join(Path(f).suffix.lower() or Path(f).name.lower() for f in open_files[:8]))
    if lang_mix:
        parts.append("language_mix=" + " ".join(sorted(lang_mix.keys())[:8]))
    return " ".join(parts)


def history_text(obj: Dict, last_n: int = 4, include_results: bool = True) -> str:
    parts: List[str] = []
    history = obj.get("history", []) or []
    for item in history[-last_n:]:
        role = item.get("role", "")
        if role == "user":
            parts.append("prev_user: " + safe_text(item.get("content", "")))
        elif role == "assistant_action":
            action = safe_text(item.get("name", ""))
            if include_results:
                result = safe_text(item.get("result_summary", ""))
                parts.append(f"prev_action: {action} result: {result}")
            else:
                parts.append(f"prev_action: {action}")
    return " ".join(parts)


def trajectory_text(obj: Dict) -> str:
    actions = [
        safe_text(item.get("name", ""))
        for item in (obj.get("history", []) or [])
        if item.get("role") == "assistant_action"
    ]
    return "action_trajectory: " + " ".join(actions) if actions else ""


def build_text(obj: Dict, mode: str) -> str:
    prompt = "current_prompt: " + safe_text(obj.get("current_prompt", ""))
    if mode == "current":
        return prompt
    if mode == "recent4":
        return " ".join([history_text(obj, last_n=4), prompt]).strip()
    if mode == "trajectory_recent4":
        return " ".join([trajectory_text(obj), history_text(obj, last_n=4), prompt]).strip()
    if mode == "trajectory_meta_recent6":
        return " ".join([meta_tokens(obj), trajectory_text(obj), history_text(obj, last_n=6), prompt]).strip()
    if mode == "meta_full_history":
        return " ".join([meta_tokens(obj), trajectory_text(obj), history_text(obj, last_n=12), prompt]).strip()
    raise ValueError(f"Unknown text_mode: {mode}")


def load_examples(data_dir: Path, cfg: ExperimentConfig) -> Tuple[List[str], List[int], List[str]]:
    label_map = read_labels(data_dir / "train_labels.csv")
    label_to_id = {label: idx for idx, label in enumerate(ALL_ACTIONS)}
    texts: List[str] = []
    labels: List[int] = []
    ids: List[str] = []

    with (data_dir / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            sample_id = safe_text(obj.get("id", ""))
            action = label_map.get(sample_id)
            if action is None:
                continue
            ids.append(sample_id)
            texts.append(build_text(obj, cfg.text_mode))
            labels.append(label_to_id[action])
    return texts, labels, ids


def stratified_cap(texts: List[str], labels: List[int], cap: int, seed: int) -> Tuple[List[str], List[int]]:
    if cap <= 0 or len(labels) <= cap:
        return texts, labels
    indices = np.arange(len(labels))
    kept, _ = train_test_split(
        indices,
        train_size=cap,
        random_state=seed,
        stratify=np.array(labels),
    )
    kept = sorted(int(i) for i in kept)
    return [texts[i] for i in kept], [labels[i] for i in kept]


def tokenize_texts(tokenizer, texts: List[str], max_length: int) -> List[Dict[str, List[int]]]:
    encoded = tokenizer(
        texts,
        max_length=max_length,
        truncation=True,
        padding=False,
    )
    return [dict(zip(encoded.keys(), values)) for values in zip(*encoded.values())]


def class_weights(labels: List[int], device: torch.device) -> torch.Tensor:
    counts = np.bincount(np.array(labels), minlength=len(ALL_ACTIONS)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(labels) / (len(ALL_ACTIONS) * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


def compute_loss(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor, cfg: ExperimentConfig) -> torch.Tensor:
    if cfg.loss == "weighted_ce":
        return F.cross_entropy(logits, labels, weight=weights)
    if cfg.loss == "focal":
        ce = F.cross_entropy(logits, labels, reduction="none")
        pt = torch.exp(-ce)
        sample_weights = weights[labels]
        return (sample_weights * ((1.0 - pt) ** cfg.focal_gamma) * ce).mean()
    raise ValueError(f"Unknown loss: {cfg.loss}")


def amp_dtype(name: str):
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    raise ValueError(f"Unsupported amp_dtype: {name}")


def make_linear_schedule(optimizer, total_steps: int, warmup_steps: int):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        remaining = total_steps - step
        decay_steps = max(1, total_steps - warmup_steps)
        return max(0.0, float(remaining) / float(decay_steps))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: torch.device, cfg: ExperimentConfig) -> Tuple[float, Dict, List[int]]:
    model.eval()
    preds: List[int] = []
    golds: List[int] = []
    dtype = amp_dtype(cfg.amp_dtype)

    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = model(**batch).logits
        preds.extend(torch.argmax(logits, dim=-1).detach().cpu().tolist())
        golds.extend(labels.detach().cpu().tolist())

    macro_f1 = float(f1_score(golds, preds, average="macro", zero_division=0))
    report = classification_report(
        golds,
        preds,
        labels=list(range(len(ALL_ACTIONS))),
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    return macro_f1, report, preds


def load_config(config_path: Path) -> ExperimentConfig:
    with config_path.open(encoding="utf-8") as f:
        raw = json.load(f)
    return ExperimentConfig(**raw)


def run_from_file(config_path: str) -> Dict:
    config_path = Path(config_path).resolve()
    cfg = load_config(config_path)
    root = config_path.parents[2]
    data_dir = root / "data"
    out_dir = config_path.parent
    metrics_path = out_dir / "metrics.json"

    seed_everything(cfg.seed)
    device = require_cuda()
    print(f"[{cfg.experiment_id}] CUDA device: {torch.cuda.get_device_name(0)}")
    print(f"[{cfg.experiment_id}] {cfg.description}")

    start = time.time()
    texts, labels, _ = load_examples(data_dir, cfg)
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts,
        labels,
        test_size=cfg.val_size,
        random_state=cfg.seed,
        stratify=np.array(labels),
    )
    train_texts, train_labels = stratified_cap(train_texts, train_labels, cfg.max_train_samples, cfg.seed)
    val_texts, val_labels = stratified_cap(val_texts, val_labels, cfg.max_val_samples, cfg.seed + 1)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, local_files_only=cfg.local_files_only)
    train_encodings = tokenize_texts(tokenizer, train_texts, cfg.max_length)
    val_encodings = tokenize_texts(tokenizer, val_texts, cfg.max_length)

    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    train_loader = DataLoader(
        EncodedDataset(train_encodings, train_labels),
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collator,
        pin_memory=True,
    )
    val_loader = DataLoader(
        EncodedDataset(val_encodings, val_labels),
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
    )

    id_to_label = {idx: label for idx, label in enumerate(ALL_ACTIONS)}
    label_to_id = {label: idx for idx, label in id_to_label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=len(ALL_ACTIONS),
        id2label=id_to_label,
        label2id=label_to_id,
        local_files_only=cfg.local_files_only,
    )
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.to(device)

    weights = class_weights(train_labels, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    update_steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum_steps)
    total_steps = max(1, update_steps_per_epoch * cfg.epochs)
    scheduler = make_linear_schedule(optimizer, total_steps, int(total_steps * cfg.warmup_ratio))
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp_dtype == "fp16"))
    dtype = amp_dtype(cfg.amp_dtype)

    best_macro_f1 = -1.0
    history: List[Dict] = []
    global_step = 0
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

            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        macro_f1, report, _ = evaluate(model, val_loader, device, cfg)
        best_macro_f1 = max(best_macro_f1, macro_f1)
        epoch_summary = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, len(train_loader)),
            "macro_f1": macro_f1,
            "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
        }
        history.append(epoch_summary)
        print(f"[{cfg.experiment_id}] epoch={epoch} loss={epoch_summary['train_loss']:.4f} macro_f1={macro_f1:.4f}")

    result = {
        "experiment_id": cfg.experiment_id,
        "description": cfg.description,
        "device": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "model_name": cfg.model_name,
        "text_mode": cfg.text_mode,
        "max_length": cfg.max_length,
        "loss": cfg.loss,
        "train_samples": len(train_labels),
        "val_samples": len(val_labels),
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "grad_accum_steps": cfg.grad_accum_steps,
        "best_macro_f1": best_macro_f1,
        "history": history,
        "elapsed_sec": round(time.time() - start, 2),
    }
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[{cfg.experiment_id}] saved {metrics_path}")
    return result
