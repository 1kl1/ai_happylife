import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = Path(__file__).resolve().parent
OUT_DIR = Path(__import__("os").environ.get("XGB_OUT_DIR", OUT_DIR))
METRICS_PATH = OUT_DIR / "metrics.json"
WORD_FEATURES = int(__import__("os").environ.get("XGB_WORD_FEATURES", "12000"))
CHAR_FEATURES = int(__import__("os").environ.get("XGB_CHAR_FEATURES", "10000"))
N_ESTIMATORS = int(__import__("os").environ.get("XGB_N_ESTIMATORS", "600"))
MAX_LEAVES = int(__import__("os").environ.get("XGB_MAX_LEAVES", "96"))
LEARNING_RATE = float(__import__("os").environ.get("XGB_LR", "0.055"))
SUBSAMPLE = float(__import__("os").environ.get("XGB_SUBSAMPLE", "0.86"))
COLSAMPLE = float(__import__("os").environ.get("XGB_COLSAMPLE", "0.72"))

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


def extract_enriched_text(obj: Dict) -> str:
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


def extract_meta_features(obj: Dict, enriched_text: str) -> List[float]:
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
    base.extend(float(len(p.findall(enriched_text))) for p in REGEX_PATTERNS)
    return base


def load_data() -> Tuple[List[str], np.ndarray, np.ndarray]:
    labels_df = pd.read_csv(DATA_DIR / "train_labels.csv")
    label_map = dict(zip(labels_df["id"], labels_df["action"]))
    label_to_id = {label: idx for idx, label in enumerate(ALL_ACTIONS)}
    texts: List[str] = []
    metas: List[List[float]] = []
    y: List[int] = []
    with (DATA_DIR / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            sample_id = safe_text(obj.get("id", ""))
            action = label_map.get(sample_id)
            if action is None:
                continue
            text = extract_enriched_text(obj)
            texts.append(text)
            metas.append(extract_meta_features(obj, text))
            y.append(label_to_id[action])
    return texts, np.asarray(metas, dtype=np.float32), np.asarray(y, dtype=np.int64)


def optimize_multipliers(probs: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    def loss(weights):
        pred = np.argmax(probs * np.asarray(weights), axis=1)
        return -f1_score(y_true, pred, average="macro", zero_division=0)

    res = minimize(loss, np.ones(probs.shape[1]), method="Powell", options={"maxiter": 100, "disp": False})
    weights = np.maximum(res.x, 1e-4)
    return weights / weights.mean()


def metric_pack(y_true: np.ndarray, probs: np.ndarray, tune: bool) -> Dict:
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
    start = time.time()
    texts, meta, y = load_data()
    print(f"[slm26-011] loaded samples={len(y)}", flush=True)
    word = TfidfVectorizer(max_features=WORD_FEATURES, ngram_range=(1, 2), dtype=np.float32)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=CHAR_FEATURES, dtype=np.float32)
    x_word = word.fit_transform(texts)
    x_char = char.fit_transform(texts)
    x = hstack([x_word, x_char, meta.astype(np.float32)]).tocsr()
    print(f"[slm26-011] feature shape={x.shape} nnz={x.nnz}", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(x, y))
    counts = np.bincount(y[train_idx], minlength=len(ALL_ACTIONS)).astype(np.float32)
    sample_weight = (len(train_idx) / (len(ALL_ACTIONS) * np.maximum(counts, 1.0))) ** 0.7
    sample_weight = sample_weight[y[train_idx]]

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(ALL_ACTIONS),
        tree_method="hist",
        device="cuda",
        n_estimators=N_ESTIMATORS,
        max_depth=0,
        max_leaves=MAX_LEAVES,
        learning_rate=LEARNING_RATE,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE,
        min_child_weight=2.0,
        reg_lambda=1.5,
        reg_alpha=0.05,
        max_bin=256,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=8,
    )
    print("[slm26-011] fitting XGBoost CUDA", flush=True)
    model.fit(x[train_idx], y[train_idx], sample_weight=sample_weight, verbose=False)
    probs = model.predict_proba(x[val_idx])
    result = {
        "experiment_id": "slm26-011",
        "description": "XGBoost CUDA over TF-IDF word/char n-grams plus metadata, with macro-F1 multiplier tuning.",
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "feature_shape": [int(x.shape[0]), int(x.shape[1])],
        "nnz": int(x.nnz),
        "n_estimators": N_ESTIMATORS,
        "max_leaves": MAX_LEAVES,
        "learning_rate": LEARNING_RATE,
        "subsample": SUBSAMPLE,
        "colsample_bytree": COLSAMPLE,
        "argmax": metric_pack(y[val_idx], probs, tune=False),
        "tuned": metric_pack(y[val_idx], probs, tune=True),
        "elapsed_sec": round(time.time() - start, 2),
        "xgboost_version": xgb.__version__,
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[slm26-011] argmax={result['argmax']['macro_f1']:.4f} tuned={result['tuned']['macro_f1']:.4f}", flush=True)
    print(f"[slm26-011] saved {METRICS_PATH}", flush=True)


if __name__ == "__main__":
    run()
