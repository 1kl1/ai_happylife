import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "hf_models" / "intfloat__multilingual-e5-small"
OUT_DIR = Path(__file__).resolve().parent
CACHE_PATH = OUT_DIR / "e5_embeddings.npy"
METRICS_PATH = OUT_DIR / "metrics.json"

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
    ci_status = safe_text(ws.get("last_ci_status", "none"))
    tier = safe_text(meta.get("user_tier", "free"))
    lang = safe_text(meta.get("language_pref", "unknown"))
    past_actions = [h.get("name") for h in history if h.get("role") == "assistant_action"]
    last_act = past_actions[-1] if past_actions else "none"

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


def load_examples() -> Tuple[List[str], np.ndarray, np.ndarray, List[str]]:
    labels = read_labels()
    label_to_id = {label: idx for idx, label in enumerate(ALL_ACTIONS)}
    texts: List[str] = []
    metas: List[List[float]] = []
    y: List[int] = []
    ids: List[str] = []

    with (DATA_DIR / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            sample_id = safe_text(obj.get("id", ""))
            action = labels.get(sample_id)
            if action is None:
                continue
            text = enriched_text(obj)
            ids.append(sample_id)
            texts.append("query: predict next assistant action. " + text)
            metas.append(meta_features(obj, text))
            y.append(label_to_id[action])

    return texts, np.asarray(metas, dtype=np.float32), np.asarray(y, dtype=np.int64), ids


def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-6)
    return summed / counts


@torch.no_grad()
def embed_texts(texts: List[str], batch_size: int = 192, max_length: int = 256) -> np.ndarray:
    if CACHE_PATH.exists():
        print(f"[slm26-001] loading cached embeddings: {CACHE_PATH}")
        return np.load(CACHE_PATH)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this embedding experiment.")

    print(f"[slm26-001] loading embedding model: {MODEL_DIR}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True)
    model.to("cuda:0")
    model.eval()

    chunks: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            max_length=max_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        encoded = {k: v.to("cuda:0") for k, v in encoded.items()}
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(**encoded)
            emb = mean_pool(out.last_hidden_state, encoded["attention_mask"])
            emb = F.normalize(emb, p=2, dim=1)
        chunks.append(emb.float().cpu().numpy())
        if (start // batch_size) % 20 == 0:
            print(f"[slm26-001] embedded {min(start + batch_size, len(texts))}/{len(texts)}")

    embeddings = np.vstack(chunks).astype(np.float32)
    np.save(CACHE_PATH, embeddings)
    return embeddings


def evaluate_predictions(y_true: np.ndarray, pred: np.ndarray) -> Dict:
    macro = float(f1_score(y_true, pred, average="macro", zero_division=0))
    report = classification_report(
        y_true,
        pred,
        labels=list(range(len(ALL_ACTIONS))),
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": macro,
        "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
    }


def run() -> Dict:
    start = time.time()
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    texts, meta, y, ids = load_examples()
    embeddings = embed_texts(texts)
    x = np.hstack([embeddings, meta]).astype(np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(x, y))
    x_train, x_val = x[train_idx], x[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    print("[slm26-001] fitting multinomial logistic regression")
    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=3.0,
            max_iter=600,
            class_weight="balanced",
            solver="lbfgs",
            multi_class="auto",
            n_jobs=-1,
            random_state=42,
        ),
    )
    logreg.fit(x_train, y_train)
    logreg_probs = logreg.predict_proba(x_val)
    logreg_pred = np.argmax(logreg_probs, axis=1)
    logreg_metrics = evaluate_predictions(y_val, logreg_pred)
    print(f"[slm26-001] logreg macro_f1={logreg_metrics['macro_f1']:.4f}")

    print("[slm26-001] fitting LightGBM on frozen embeddings + meta")
    gbm = lgb.LGBMClassifier(
        objective="multiclass",
        n_estimators=500,
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=18,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    gbm.fit(x_train, y_train)
    gbm_probs = gbm.predict_proba(x_val)
    gbm_pred = np.argmax(gbm_probs, axis=1)
    gbm_metrics = evaluate_predictions(y_val, gbm_pred)
    print(f"[slm26-001] lightgbm macro_f1={gbm_metrics['macro_f1']:.4f}")

    best_blend = {"weight_logreg": None, "macro_f1": -1.0, "metrics": None}
    for weight in np.linspace(0.0, 1.0, 21):
        probs = weight * logreg_probs + (1.0 - weight) * gbm_probs
        pred = np.argmax(probs, axis=1)
        metrics = evaluate_predictions(y_val, pred)
        if metrics["macro_f1"] > best_blend["macro_f1"]:
            best_blend = {
                "weight_logreg": round(float(weight), 2),
                "macro_f1": metrics["macro_f1"],
                "metrics": metrics,
            }

    result = {
        "experiment_id": "slm26-001",
        "description": "Frozen multilingual-e5-small embeddings plus metadata, evaluated with LogReg, LightGBM, and soft blend.",
        "hf_model": "intfloat/multilingual-e5-small",
        "hf_model_local_size_mb": round(sum(p.stat().st_size for p in MODEL_DIR.rglob("*") if p.is_file()) / 1024 / 1024, 1),
        "n_samples": len(y),
        "embedding_dim": int(embeddings.shape[1]),
        "meta_dim": int(meta.shape[1]),
        "val_samples": int(len(val_idx)),
        "logreg": logreg_metrics,
        "lightgbm": gbm_metrics,
        "best_blend": best_blend,
        "elapsed_sec": round(time.time() - start, 2),
    }

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    joblib.dump({"logreg": logreg, "lightgbm": gbm, "blend_weight_logreg": best_blend["weight_logreg"], "actions": ALL_ACTIONS}, OUT_DIR / "models.joblib")
    print(f"[slm26-001] saved {METRICS_PATH}")
    return result


if __name__ == "__main__":
    run()
