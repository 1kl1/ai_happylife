import csv
import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = Path(__file__).resolve().parent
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

REGEX_PATTERNS = {
    "web": re.compile(r"\b(web|search online|google|url|http|browse|documentation|docs)\b", re.I),
    "lint": re.compile(r"\b(lint|typecheck|mypy|eslint|tsc|type error|check types)\b", re.I),
    "list": re.compile(r"\b(list|ls|dir|directory|tree|folder|what files)\b", re.I),
    "glob": re.compile(r"(\*\.\w+|\bglob\b|\bpattern\b|find files?|matching files?)", re.I),
    "grep": re.compile(r"\b(grep|search for|find text|where is|defined|occurrences?)\b", re.I),
    "patch": re.compile(r"\b(patch|diff|apply patch|hunk)\b", re.I),
    "test": re.compile(r"\b(pytest|jest|test suite|run tests?|spec|failing test)\b", re.I),
    "bash": re.compile(r"\b(bash|shell|terminal|command|execute|npm run|make|build)\b", re.I),
    "plan": re.compile(r"\b(plan|steps?|roadmap|strategy|todo|break down)\b", re.I),
    "respond": re.compile(r"\b(explain|summari[sz]e|tell me|what does|why|how does)\b", re.I),
    "write": re.compile(r"\b(create file|new file|write file|overwrite|save as)\b", re.I),
    "edit": re.compile(r"\b(edit|modify|update|change|replace|refactor|fix|patch it)\b", re.I),
    "ask": re.compile(r"(\?|\bshould i\b|\bdo you want\b|\bwhich one\b|\bclarify\b)", re.I),
}


def safe(value) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def parse_step(sample_id: str) -> int:
    match = re.search(r"-step_(\d+)$", sample_id)
    return int(match.group(1)) if match else -1


def load_data():
    with (DATA_DIR / "train_labels.csv").open(newline="", encoding="utf-8") as f:
        label_map = {row["id"]: row["action"] for row in csv.DictReader(f)}

    ids, samples, labels = [], [], []
    with (DATA_DIR / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            sample = json.loads(line)
            sample_id = safe(sample.get("id", ""))
            action = label_map.get(sample_id)
            if action is None:
                continue
            ids.append(sample_id)
            samples.append(sample)
            labels.append(action)
    return ids, samples, labels


def assistant_actions(sample):
    return [
        safe(item.get("name", ""))
        for item in (sample.get("history", []) or [])
        if item.get("role") == "assistant_action"
    ]


def compact_args(args):
    if not isinstance(args, dict):
        return ""
    pieces = []
    for key in ("path", "scope", "pattern", "cmd", "command", "file", "query"):
        if key in args:
            pieces.append(f"{key}={safe(args.get(key))}")
    return " ".join(pieces)


def meta_tokens(sample):
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    open_files = ws.get("open_files", []) or []
    lang_mix = ws.get("language_mix", {}) or {}
    suffixes = [Path(safe(path)).suffix.lower() or Path(safe(path)).name.lower() for path in open_files[:10]]
    return " ".join(
        [
            f"user_tier={safe(meta.get('user_tier', 'unknown'))}",
            f"language_pref={safe(meta.get('language_pref', 'unknown'))}",
            f"ci={safe(ws.get('last_ci_status', 'none'))}",
            f"dirty={int(bool(ws.get('git_dirty', False)))}",
            "open_suffixes=" + " ".join(suffixes),
            "lang_mix=" + " ".join(sorted(lang_mix.keys())[:8]),
        ]
    )


def history_text(sample, last_n=10):
    parts = []
    for item in (sample.get("history", []) or [])[-last_n:]:
        role = item.get("role", "")
        if role == "user":
            parts.append("prev_user " + safe(item.get("content", "")))
        elif role == "assistant_action":
            parts.append(
                "prev_action "
                + safe(item.get("name", ""))
                + " "
                + compact_args(item.get("args", {}))
                + " result "
                + safe(item.get("result_summary", ""))
            )
    return " ".join(parts)


def build_text(sample, mode):
    current = "current " + safe(sample.get("current_prompt", ""))
    actions = assistant_actions(sample)
    trajectory = "trajectory " + " ".join(actions) if actions else "trajectory none"
    if mode == "current":
        return current
    if mode == "history":
        return " ".join([trajectory, history_text(sample, 8), current])
    if mode == "rich":
        return " ".join([meta_tokens(sample), trajectory, history_text(sample, 10), current])
    raise ValueError(mode)


def bucket(value, bounds):
    try:
        value = int(value or 0)
    except Exception:
        value = 0
    for bound in bounds:
        if value <= bound:
            return f"le_{bound}"
    return f"gt_{bounds[-1]}"


def dict_features(sample, sample_id, rich_text):
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    hist = sample.get("history", []) or []
    actions = assistant_actions(sample)
    open_files = ws.get("open_files", []) or []
    last_action = actions[-1] if actions else "none"
    feats = {
        "step": f"s{parse_step(sample_id)}",
        "turn": bucket(meta.get("turn_index", 0), [1, 2, 3, 5, 8, 12, 18]),
        "elapsed": bucket(meta.get("elapsed_session_sec", 0), [90, 180, 360, 720, 1400]),
        "budget": bucket(meta.get("budget_tokens_remaining", 0), [10000, 50000, 100000, 150000]),
        "loc": bucket(ws.get("loc", 0), [1000, 5000, 15000, 40000, 100000]),
        "tier": safe(meta.get("user_tier", "unknown")),
        "lang": safe(meta.get("language_pref", "unknown")),
        "ci": safe(ws.get("last_ci_status", "none")),
        "dirty": str(int(bool(ws.get("git_dirty", False)))),
        "last_action": last_action,
        "n_history": bucket(len(hist), [0, 2, 4, 8, 12, 20]),
        "n_actions": bucket(len(actions), [0, 1, 2, 4, 6, 10]),
        "n_open": bucket(len(open_files), [0, 1, 2, 4, 8]),
    }
    for action in ALL_ACTIONS:
        feats[f"cnt_{action}"] = bucket(actions.count(action), [0, 1, 2, 4])
    for name, pattern in REGEX_PATTERNS.items():
        feats[f"rx_{name}"] = bucket(len(pattern.findall(rich_text)), [0, 1, 2, 4])
    for path in open_files[:6]:
        suffix = Path(safe(path)).suffix.lower()
        if suffix:
            feats[f"open_suffix_{suffix}"] = "1"
    return feats


def align_scores(model, x, classes):
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    if hasattr(model, "predict_proba"):
        raw = model.predict_proba(x)
        out = np.zeros((x.shape[0], len(classes)), dtype=np.float32)
        for col, label in enumerate(model.classes_):
            idx = int(label) if isinstance(label, (int, np.integer)) else class_to_idx[str(label)]
            out[:, idx] = raw[:, col]
        return out

    raw = model.decision_function(x)
    if raw.ndim == 1:
        raw = np.vstack([-raw, raw]).T
    out = np.zeros((x.shape[0], len(classes)), dtype=np.float32)
    for col, label in enumerate(model.classes_):
        idx = int(label) if isinstance(label, (int, np.integer)) else class_to_idx[str(label)]
        out[:, idx] = raw[:, col]
    # Convert arbitrary margins into a comparable per-row softmax-like score.
    out = out - out.max(axis=1, keepdims=True)
    np.exp(out, out=out)
    denom = np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    return out / denom


def tune_multipliers(scores, y_true):
    def loss(log_weights):
        weights = np.exp(log_weights)
        preds = np.argmax(scores * weights, axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    res = minimize(loss, np.zeros(scores.shape[1]), method="Powell", options={"maxiter": 80, "disp": False})
    weights = np.exp(res.x)
    return weights / weights.mean()


def evaluate_scores(name, scores, y_true, classes, result):
    preds = np.argmax(scores, axis=1)
    macro = float(f1_score(y_true, preds, average="macro", zero_division=0))
    weights = tune_multipliers(scores, y_true)
    tuned_preds = np.argmax(scores * weights, axis=1)
    tuned_macro = float(f1_score(y_true, tuned_preds, average="macro", zero_division=0))
    report = classification_report(
        y_true,
        tuned_preds,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    result["models"][name] = {
        "macro_f1": macro,
        "tuned_macro_f1": tuned_macro,
        "multipliers": {classes[i]: float(weights[i]) for i in range(len(classes))},
        "per_class_f1": {label: report[label]["f1-score"] for label in classes},
    }
    print(f"[slm27-001] {name}: macro={macro:.4f} tuned={tuned_macro:.4f}")
    return tuned_macro, weights


def main():
    start = time.time()
    ids, samples, labels = load_data()
    classes = ALL_ACTIONS
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    y = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)

    texts_current = [build_text(sample, "current") for sample in samples]
    texts_history = [build_text(sample, "history") for sample in samples]
    texts_rich = [build_text(sample, "rich") for sample in samples]
    dicts = [dict_features(sample, sample_id, text) for sample, sample_id, text in zip(samples, ids, texts_rich)]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(y)), y))
    y_train, y_val = y[train_idx], y[val_idx]

    print("[slm27-001] vectorizing...")
    rich_word = TfidfVectorizer(max_features=45000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    rich_char = TfidfVectorizer(max_features=45000, min_df=3, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    curr_word = TfidfVectorizer(max_features=25000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    dict_vec = DictVectorizer()

    x_rich_word = rich_word.fit_transform(texts_rich)
    x_rich_char = rich_char.fit_transform(texts_rich)
    x_curr_word = curr_word.fit_transform(texts_current)
    x_dict = dict_vec.fit_transform(dicts)
    scaler = MaxAbsScaler()
    x_dict = scaler.fit_transform(x_dict)
    x_full = hstack([x_rich_word, x_rich_char, x_curr_word, x_dict], format="csr")
    x_lean = hstack([x_rich_word, x_dict], format="csr")
    x_hist_char = hstack([x_rich_char, x_dict], format="csr")
    print(f"[slm27-001] feature shapes full={x_full.shape} lean={x_lean.shape}")

    model_specs = [
        (
            "sgd_log_full",
            SGDClassifier(
                loss="log_loss",
                alpha=2e-5,
                penalty="elasticnet",
                l1_ratio=0.08,
                class_weight="balanced",
                max_iter=18,
                tol=1e-4,
                random_state=42,
                n_jobs=-1,
            ),
            x_full,
        ),
        (
            "linear_svc_full",
            LinearSVC(C=0.72, class_weight="balanced", random_state=42, dual="auto", max_iter=4000),
            x_full,
        ),
        (
            "ridge_lean",
            RidgeClassifier(alpha=1.2, class_weight="balanced"),
            x_lean,
        ),
        (
            "logreg_lean",
            LogisticRegression(
                C=2.0,
                class_weight="balanced",
                solver="saga",
                penalty="l2",
                max_iter=220,
                tol=1e-3,
                n_jobs=-1,
                random_state=42,
            ),
            x_lean,
        ),
        (
            "sgd_char",
            SGDClassifier(
                loss="modified_huber",
                alpha=1e-5,
                penalty="l2",
                class_weight="balanced",
                max_iter=20,
                tol=1e-4,
                random_state=7,
                n_jobs=-1,
            ),
            x_hist_char,
        ),
    ]

    result = {
        "experiment_id": "slm27-001",
        "description": "Future-history-free fast linear stack over rich current/history/meta text, action args, char n-grams, and categorical features.",
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "classes": classes,
        "models": {},
    }

    scores = {}
    for name, model, x_mat in model_specs:
        print(f"[slm27-001] fitting {name}...")
        model.fit(x_mat[train_idx], y_train)
        score = align_scores(model, x_mat[val_idx], classes)
        scores[name] = score
        evaluate_scores(name, score, y_val, classes, result)

    print("[slm27-001] blending...")
    names = list(scores)
    best = {"macro_f1": -1.0}
    rng = np.random.default_rng(42)
    candidates = [np.ones(len(names), dtype=np.float32)]
    candidates += [np.eye(len(names), dtype=np.float32)[i] for i in range(len(names))]
    candidates += [rng.dirichlet(np.ones(len(names)) * 1.5).astype(np.float32) for _ in range(80)]
    for weights in candidates:
        weights = weights / max(float(weights.sum()), 1e-12)
        blend = sum(float(w) * scores[name] for w, name in zip(weights, names))
        mult = tune_multipliers(blend, y_val)
        preds = np.argmax(blend * mult, axis=1)
        macro = float(f1_score(y_val, preds, average="macro", zero_division=0))
        if macro > best["macro_f1"]:
            best = {
                "macro_f1": macro,
                "model_weights": {name: float(w) for w, name in zip(weights, names)},
                "multipliers": {classes[i]: float(mult[i]) for i in range(len(classes))},
            }
            print(f"[slm27-001] new blend={macro:.4f} weights={best['model_weights']}")

    result["best_blend"] = best
    result["elapsed_sec"] = round(time.time() - start, 2)
    result["feature_shape_full"] = list(x_full.shape)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best_blend": best, "elapsed_sec": result["elapsed_sec"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
