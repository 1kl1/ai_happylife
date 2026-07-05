import csv
import json
import math
import os
import re
import time
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = Path(os.environ.get("HASH_OUT_DIR", Path(__file__).resolve().parent))
METRICS_PATH = OUT_DIR / "metrics.json"
CACHE_PATH = Path(os.environ.get("HASH_CACHE_PATH", OUT_DIR / "hashed_features.npz"))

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

REGEX_PATTERNS = [
    re.compile(r"\b(web|search|google|url|http|online|browse|documentation|docs|api doc)\b", re.I),
    re.compile(r"\b(lint|typecheck|mypy|flake8|eslint|tsc|type error|syntax error|check types)\b", re.I),
    re.compile(r"\b(list|ls|dir|directory|tree|folder|files in|what files)\b", re.I),
    re.compile(r"\b(glob|pattern|\*\.\w+|find file|locate file|matching files)\b", re.I),
    re.compile(r"\b(grep|search for|find text|where is defined|string match|contains)\b", re.I),
    re.compile(r"\b(patch|diff|apply patch|git apply|hunk)\b", re.I),
    re.compile(r"\b(pytest|jest|run test|test suite|spec|failing test|unittest)\b", re.I),
    re.compile(r"\b(sh|bash|terminal|command|execute|shell|git commit|npm run|make)\b", re.I),
    re.compile(r"\b(plan|step by step|let's first|roadmap|strategy|break down|todo)\b", re.I),
    re.compile(r"\b(explain|summarize|tell me|what does|why did|how does|respond)\b", re.I),
    re.compile(r"\b(create file|new file|write to file|save as)\b", re.I),
    re.compile(r"\b(edit|modify|update|change|replace|refactor)\b", re.I),
    re.compile(r"(\?|\bshould i\b|\bdo you want\b|\bwhich one\b|\bclarify\b)", re.I),
]

TOKEN_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_./-]*|\d+|[^\s]")
WORD_BUCKETS = 1 << 19
CHAR_BUCKETS = 1 << 19
NUM_BUCKETS = WORD_BUCKETS + CHAR_BUCKETS
MAX_FEATURES_PER_SAMPLE = 1200
EMBED_DIM = int(os.environ.get("HASH_EMBED_DIM", "96"))
HIDDEN_DIM = int(os.environ.get("HASH_HIDDEN_DIM", "384"))
DROPOUT = float(os.environ.get("HASH_DROPOUT", "0.25"))
EPOCHS = int(os.environ.get("HASH_EPOCHS", "12"))
LEARNING_RATE = float(os.environ.get("HASH_LR", "0.0012"))
WEIGHT_POWER = float(os.environ.get("HASH_WEIGHT_POWER", "0.75"))


def safe_text(value) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def read_labels() -> Dict[str, str]:
    with (DATA_DIR / "train_labels.csv").open(newline="", encoding="utf-8") as f:
        return {row["id"]: row["action"] for row in csv.DictReader(f)}


def enriched_text(obj: Dict) -> str:
    parts: List[str] = []
    history = obj.get("history", []) or []
    act_seq = [safe_text(h.get("name", "")) for h in history if h.get("role") == "assistant_action"]
    if act_seq:
        parts.append("full_action_trajectory " + " ".join(act_seq))

    for h in history[-6:]:
        role = h.get("role", "")
        if role == "user":
            content = safe_text(h.get("content", ""))
            if content:
                parts.append("prev_user_say " + content)
        elif role == "assistant_action":
            parts.append(
                "prev_act_was "
                + safe_text(h.get("name", ""))
                + " "
                + safe_text(h.get("result_summary", ""))
            )
    current = safe_text(obj.get("current_prompt", ""))
    if current:
        parts.append("curr_prompt " + current)
    return " ".join(parts)


def meta_features(obj: Dict, text: str) -> List[float]:
    meta = obj.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    history = obj.get("history", []) or []
    open_files = ws.get("open_files", []) or []
    past_actions = [h.get("name") for h in history if h.get("role") == "assistant_action"]
    last_act = past_actions[-1] if past_actions else "none"
    ci_status = safe_text(ws.get("last_ci_status", "none"))
    tier = safe_text(meta.get("user_tier", "free"))
    lang = safe_text(meta.get("language_pref", "unknown"))

    base = [
        float(meta.get("turn_index", 0) or 0),
        float(meta.get("elapsed_session_sec", 0) or 0),
        float(meta.get("budget_tokens_remaining", 0) or 0),
        float(ws.get("loc", 0) or 0),
        float(bool(ws.get("git_dirty", False))),
        float(len(open_files)),
        float(any("test" in f.lower() or "spec" in f.lower() for f in open_files)),
        float(any(f.endswith(".py") for f in open_files)),
        float(any(f.endswith((".toml", ".yaml", ".yml", ".json")) for f in open_files)),
        float(ci_status == "failed"),
        float(ci_status == "passed"),
        float(tier == "pro"),
        float(tier == "enterprise"),
        float(lang == "ko"),
        float(lang == "mixed"),
        float(len(past_actions)),
        float(sum(a in ("read_file", "grep_search", "list_directory", "glob_pattern") for a in past_actions)),
        float(sum(a in ("edit_file", "apply_patch", "write_file") for a in past_actions)),
        float(sum(a in ("run_tests", "run_bash", "lint_or_typecheck") for a in past_actions)),
    ]
    base.append(base[9] * base[17])
    base.append(base[9] * base[18])
    base.extend(float(last_act == action) for action in ALL_ACTIONS)
    base.extend(float(len(p.findall(text))) for p in REGEX_PATTERNS)
    return base


def hash_token(token: str, namespace_offset: int, buckets: int) -> int:
    return namespace_offset + (zlib.crc32(token.encode("utf-8", "ignore")) % buckets)


def text_to_feature_ids(text: str) -> np.ndarray:
    lowered = text.lower()
    words = TOKEN_RE.findall(lowered)
    feats: List[int] = []
    for i, w in enumerate(words):
        feats.append(hash_token("w:" + w, 0, WORD_BUCKETS))
        if i + 1 < len(words):
            feats.append(hash_token("wb:" + w + " " + words[i + 1], 0, WORD_BUCKETS))

    char_text = " " + lowered[:1400] + " "
    char_feats: List[int] = []
    for n in (3, 4, 5):
        limit = max(0, len(char_text) - n + 1)
        for i in range(limit):
            char_feats.append(hash_token("c:" + char_text[i : i + n], WORD_BUCKETS, CHAR_BUCKETS))

    feats.extend(char_feats)
    if not feats:
        feats = [0]
    unique = np.unique(np.asarray(feats, dtype=np.int64))
    if len(unique) > MAX_FEATURES_PER_SAMPLE:
        unique = unique[:MAX_FEATURES_PER_SAMPLE]
    return unique.astype(np.int64)


def build_or_load_cache() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if CACHE_PATH.exists():
        cached = np.load(CACHE_PATH)
        return cached["ids"], cached["offsets"], cached["meta"], cached["labels"]

    start = time.time()
    labels = read_labels()
    label_to_id = {label: idx for idx, label in enumerate(ALL_ACTIONS)}
    all_ids: List[np.ndarray] = []
    offsets = [0]
    metas: List[List[float]] = []
    y: List[int] = []
    with (DATA_DIR / "train.jsonl").open(encoding="utf-8") as f:
        for row_idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            sample_id = safe_text(obj.get("id", ""))
            action = labels.get(sample_id)
            if action is None:
                continue
            text = enriched_text(obj)
            feature_ids = text_to_feature_ids(text)
            all_ids.append(feature_ids)
            offsets.append(offsets[-1] + len(feature_ids))
            metas.append(meta_features(obj, text))
            y.append(label_to_id[action])
            if row_idx and row_idx % 10000 == 0:
                print(f"[slm26-010] hashed {row_idx} rows", flush=True)

    ids = np.concatenate(all_ids).astype(np.int64)
    offsets_arr = np.asarray(offsets, dtype=np.int64)
    meta_arr = np.asarray(metas, dtype=np.float32)
    labels_arr = np.asarray(y, dtype=np.int64)
    np.savez_compressed(CACHE_PATH, ids=ids, offsets=offsets_arr, meta=meta_arr, labels=labels_arr)
    print(f"[slm26-010] cache built in {time.time() - start:.1f}s with nnz={len(ids)}", flush=True)
    return ids, offsets_arr, meta_arr, labels_arr


class HashDataset(Dataset):
    def __init__(self, ids: np.ndarray, offsets: np.ndarray, meta: np.ndarray, labels: np.ndarray, indices: np.ndarray):
        self.ids = ids
        self.offsets = offsets
        self.meta = meta
        self.labels = labels
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        idx = int(self.indices[item])
        start, end = int(self.offsets[idx]), int(self.offsets[idx + 1])
        return self.ids[start:end], self.meta[idx], int(self.labels[idx])


def collate(batch):
    ids_parts, metas, labels = zip(*batch)
    lengths = [len(x) for x in ids_parts]
    offsets = np.cumsum([0] + lengths[:-1]).astype(np.int64)
    ids = np.concatenate(ids_parts).astype(np.int64)
    return (
        torch.from_numpy(ids),
        torch.from_numpy(offsets),
        torch.tensor(np.stack(metas), dtype=torch.float32),
        torch.tensor(labels, dtype=torch.long),
    )


class HashBagClassifier(nn.Module):
    def __init__(self, meta_dim: int, embed_dim: int = EMBED_DIM, hidden_dim: int = HIDDEN_DIM, dropout: float = DROPOUT):
        super().__init__()
        self.bag = nn.EmbeddingBag(NUM_BUCKETS, embed_dim, mode="mean")
        self.meta_norm = nn.LayerNorm(meta_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(embed_dim + meta_dim),
            nn.Linear(embed_dim + meta_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, len(ALL_ACTIONS)),
        )

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
        x_text = self.bag(ids, offsets)
        x_meta = self.meta_norm(meta)
        return self.net(torch.cat([x_text, x_meta], dim=1))


def normalize_meta(meta: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    mean = meta[train_idx].mean(axis=0, keepdims=True)
    std = meta[train_idx].std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (meta - mean) / std


def class_weights(labels: np.ndarray, train_idx: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels[train_idx], minlength=len(ALL_ACTIONS)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = (len(train_idx) / (len(ALL_ACTIONS) * counts)) ** WEIGHT_POWER
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)


@torch.no_grad()
def predict_probs(model, loader, device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs: List[np.ndarray] = []
    golds: List[np.ndarray] = []
    for ids, offsets, meta, labels in loader:
        ids = ids.to(device, non_blocking=True)
        offsets = offsets.to(device, non_blocking=True)
        meta = meta.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(ids, offsets, meta)
        probs.append(F.softmax(logits, dim=1).float().cpu().numpy())
        golds.append(labels.numpy())
    return np.vstack(probs), np.concatenate(golds)


def optimize_multipliers(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    def loss(weights):
        pred = np.argmax(probs * np.asarray(weights), axis=1)
        return -f1_score(y_true, pred, average="macro", zero_division=0)

    res = minimize(loss, np.ones(probs.shape[1]), method="Powell", options={"maxiter": 100, "disp": False})
    weights = np.maximum(res.x, 1e-4)
    return weights / weights.mean()


def report_metrics(y_true: np.ndarray, probs: np.ndarray, tune: bool) -> Dict:
    weights = np.ones(probs.shape[1])
    if tune:
        weights = optimize_multipliers(probs, y_true)
    pred = np.argmax(probs * weights, axis=1)
    report = classification_report(
        y_true,
        pred,
        labels=list(range(len(ALL_ACTIONS))),
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "weights": [round(float(w), 4) for w in weights],
        "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
    }


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for slm26-010.")
    start = time.time()
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    ids, offsets, meta, labels = build_or_load_cache()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(labels)), labels))
    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    meta = normalize_meta(meta, train_idx).astype(np.float32)

    train_loader = DataLoader(
        HashDataset(ids, offsets, meta, labels, train_idx),
        batch_size=768,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        HashDataset(ids, offsets, meta, labels, val_idx),
        batch_size=1536,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
        pin_memory=True,
    )

    device = torch.device("cuda:0")
    model = HashBagClassifier(meta_dim=meta.shape[1]).to(device)
    weights = class_weights(labels, train_idx, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    epochs = EPOCHS
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * 0.06)

    def lr_factor(step):
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        return max(0.05, float(total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda")
    history = []
    best = {"epoch": None, "argmax": None, "tuned": None}
    global_step = 0

    print(f"[slm26-010] train={len(train_idx)} val={len(val_idx)} nnz={len(ids)} device={torch.cuda.get_device_name(0)}", flush=True)
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for feature_ids, batch_offsets, batch_meta, batch_labels in train_loader:
            feature_ids = feature_ids.to(device, non_blocking=True)
            batch_offsets = batch_offsets.to(device, non_blocking=True)
            batch_meta = batch_meta.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(feature_ids, batch_offsets, batch_meta)
                loss = F.cross_entropy(logits, batch_labels, weight=weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += float(loss.detach().cpu())
            global_step += 1

        probs, golds = predict_probs(model, val_loader, device)
        argmax_metrics = report_metrics(golds, probs, tune=False)
        tuned_metrics = report_metrics(golds, probs, tune=True)
        row = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "argmax_macro_f1": argmax_metrics["macro_f1"],
            "tuned_macro_f1": tuned_metrics["macro_f1"],
            "elapsed_sec": round(time.time() - start, 2),
            "global_step": global_step,
        }
        history.append(row)
        if best["tuned"] is None or tuned_metrics["macro_f1"] > best["tuned"]["macro_f1"]:
            best = {"epoch": epoch, "argmax": argmax_metrics, "tuned": tuned_metrics}
        print(
            f"[slm26-010] epoch={epoch} loss={row['train_loss']:.4f} "
            f"argmax={row['argmax_macro_f1']:.4f} tuned={row['tuned_macro_f1']:.4f} "
            f"elapsed={row['elapsed_sec']}s",
            flush=True,
        )

    result = {
        "experiment_id": "slm26-010",
        "description": "GPU EmbeddingBag classifier over hashed word/char n-grams plus metadata, with validation probability multiplier tuning.",
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "num_buckets": NUM_BUCKETS,
        "nnz": int(len(ids)),
        "epochs": epochs,
        "embed_dim": EMBED_DIM,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "learning_rate": LEARNING_RATE,
        "class_weight_power": WEIGHT_POWER,
        "best": best,
        "history": history,
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[slm26-010] saved {METRICS_PATH}", flush=True)


if __name__ == "__main__":
    run()
