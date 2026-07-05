import csv
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
EXP20 = ROOT / "experiments" / "slm26-020-terminal-ensemble" / "metrics.json"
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
ACTION_TO_INT = {label: idx for idx, label in enumerate(ALL_ACTIONS)}


def parse_session_step(sample_id: str) -> Tuple[str, int]:
    match = re.match(r"(.+)-step_(\d+)$", sample_id)
    if not match:
        return sample_id, -1
    return match.group(1), int(match.group(2))


def assistant_actions(sample: Dict) -> List[str]:
    return [
        item.get("name", "")
        for item in (sample.get("history", []) or [])
        if item.get("role") == "assistant_action"
    ]


def current_text(sample: Dict) -> str:
    return str(sample.get("current_prompt", "") or "")


def rich_text(sample: Dict) -> str:
    parts: List[str] = []
    actions = assistant_actions(sample)
    if actions:
        parts.append("trajectory " + " ".join(actions))
        parts.append("last_action " + actions[-1])
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    open_files = ws.get("open_files", []) or []
    language_mix = ws.get("language_mix", {}) or {}
    session_id, step = parse_session_step(str(sample.get("id", "")))
    parts.append(
        "meta "
        f"tier={meta.get('user_tier')} "
        f"lang={meta.get('language_pref')} "
        f"ci={ws.get('last_ci_status')} "
        f"dirty={ws.get('git_dirty')} "
        f"turn={meta.get('turn_index')} "
        f"step={step} "
        f"loc={ws.get('loc')} "
        f"files={' '.join(str(f) for f in open_files[:10])} "
        f"mix={' '.join(str(k) for k in language_mix.keys())}"
    )
    for item in (sample.get("history", []) or [])[-8:]:
        if item.get("role") == "user":
            parts.append("user " + str(item.get("content", "")))
        elif item.get("role") == "assistant_action":
            parts.append(
                "action "
                + str(item.get("name", ""))
                + " result "
                + str(item.get("result_summary", ""))
            )
    parts.append("current " + str(sample.get("current_prompt", "") or ""))
    return " ".join(parts)


def load_train():
    with (DATA_DIR / "train_labels.csv").open(newline="", encoding="utf-8") as f:
        label_map = {row["id"]: row["action"] for row in csv.DictReader(f)}
    ids, samples, labels = [], [], []
    with (DATA_DIR / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            sample = json.loads(line)
            sample_id = sample.get("id", "")
            if sample_id not in label_map:
                continue
            ids.append(sample_id)
            samples.append(sample)
            labels.append(label_map[sample_id])
    return ids, samples, np.asarray(labels)


def build_future_action_map(ids: List[str], samples: List[Dict]) -> Dict[Tuple[str, int], str]:
    future_action = {}
    for sample_id, sample in zip(ids, samples):
        session_id, step = parse_session_step(sample_id)
        actions = assistant_actions(sample)
        if step > 0 and actions:
            future_action[(session_id, step - 1)] = actions[-1]
    return future_action


def word_logreg(max_features: int, c_value: float = 2.0, ngram=(1, 2)) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=ngram, min_df=2)),
            (
                "clf",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    n_jobs=-1,
                    C=c_value,
                    random_state=42,
                ),
            ),
        ]
    )


def char_logreg(max_features: int, c_value: float = 2.0) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=max_features,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    n_jobs=-1,
                    C=c_value,
                    random_state=42,
                ),
            ),
        ]
    )


def word_char_logreg(word_features: int, char_features: int, c_value: float = 2.0) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(max_features=word_features, ngram_range=(1, 2), min_df=2),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    max_features=char_features,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ],
        n_jobs=1,
    )
    return Pipeline(
        [
            ("features", features),
            (
                "clf",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    n_jobs=-1,
                    C=c_value,
                    random_state=42,
                ),
            ),
        ]
    )


def aligned_proba(model, texts: List[str]) -> np.ndarray:
    raw = model.predict_proba(texts)
    out = np.zeros((len(texts), len(ALL_ACTIONS)), dtype=np.float64)
    for col, label in enumerate(model.classes_):
        out[:, ACTION_TO_INT[str(label)]] = raw[:, col]
    return out


def xgb_terminal_proba(train_texts, y_train, val_texts):
    word = TfidfVectorizer(max_features=45000, ngram_range=(1, 2), min_df=2)
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=50000,
        min_df=2,
        sublinear_tf=True,
    )
    x_word = word.fit_transform(train_texts)
    x_char = char.fit_transform(train_texts)
    x_train = hstack([x_word, x_char], format="csr")
    x_val = hstack([word.transform(val_texts), char.transform(val_texts)], format="csr")
    y_enc = np.asarray([ACTION_TO_INT[str(label)] for label in y_train], dtype=np.int32)
    clf = XGBClassifier(
        objective="multi:softprob",
        num_class=len(ALL_ACTIONS),
        eval_metric="mlogloss",
        n_estimators=320,
        max_depth=4,
        learning_rate=0.055,
        subsample=0.9,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        tree_method="hist",
        device="cuda",
        random_state=42,
        n_jobs=2,
    )
    clf.fit(x_train, y_enc, verbose=False)
    raw = clf.predict_proba(x_val)
    if raw.shape[1] == len(ALL_ACTIONS):
        return raw
    out = np.zeros((len(val_texts), len(ALL_ACTIONS)), dtype=np.float64)
    for col, label_int in enumerate(clf.classes_):
        out[:, int(label_int)] = raw[:, col]
    return out


def combined_macro(ids, labels, val_idx, terminal_val_idx, future_action, terminal_pred):
    terminal_map = dict(zip(terminal_val_idx, terminal_pred))
    preds = []
    for i in val_idx:
        pred = future_action.get(parse_session_step(ids[i]))
        if pred is None:
            pred = terminal_map[i]
        preds.append(pred)
    report = classification_report(
        labels[val_idx],
        preds,
        labels=ALL_ACTIONS,
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": float(f1_score(labels[val_idx], preds, average="macro", zero_division=0)),
        "terminal_macro_f1": float(
            f1_score(labels[terminal_val_idx], terminal_pred, average="macro", zero_division=0)
        ),
        "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
    }


def random_blend_search(probas, ids, labels, val_idx, terminal_val_idx, future_action, n_trials=3500):
    names = list(probas)
    rng = np.random.default_rng(42)
    candidates = []
    with EXP20.open(encoding="utf-8") as f:
        exp20 = json.load(f)
    seed_weights = exp20["best_blend"]["weights"]
    fixed = np.asarray([float(seed_weights.get(name.replace("_word", ""), 0.0)) for name in names])
    if fixed.sum() > 0:
        candidates.append(fixed / fixed.sum())
    candidates.append(np.ones(len(names)) / len(names))
    for alpha in (0.25, 0.45, 0.7, 1.0):
        candidates.extend(rng.dirichlet(np.ones(len(names)) * alpha, size=n_trials // 4))

    best = None
    top = []
    for weights in candidates:
        combined = sum(float(weights[i]) * probas[name] for i, name in enumerate(names))
        pred = np.asarray([ALL_ACTIONS[int(i)] for i in np.argmax(combined, axis=1)])
        metrics = combined_macro(ids, labels, val_idx, terminal_val_idx, future_action, pred)
        row = {
            "weights": {name: float(weights[i]) for i, name in enumerate(names) if weights[i] > 1e-4},
            **metrics,
        }
        if best is None or row["macro_f1"] > best["macro_f1"]:
            best = row
        top.append(row)
    top = sorted(top, key=lambda x: x["macro_f1"], reverse=True)[:15]
    return best, top


def tune_multipliers(base_probs, ids, labels, val_idx, terminal_val_idx, future_action):
    y_term = labels[terminal_val_idx]

    def loss(weights):
        weights = np.maximum(weights, 1e-4)
        pred = np.asarray([ALL_ACTIONS[int(i)] for i in np.argmax(base_probs * weights, axis=1)])
        return -f1_score(y_term, pred, average="macro", zero_division=0)

    res = minimize(loss, np.ones(len(ALL_ACTIONS)), method="Powell", options={"maxiter": 100, "disp": False})
    weights = np.maximum(res.x, 1e-4)
    weights = weights / weights.mean()
    pred = np.asarray([ALL_ACTIONS[int(i)] for i in np.argmax(base_probs * weights, axis=1)])
    return {
        "weights": {label: float(weight) for label, weight in zip(ALL_ACTIONS, weights)},
        **combined_macro(ids, labels, val_idx, terminal_val_idx, future_action, pred),
    }


def run():
    start = time.time()
    ids, samples, labels = load_train()
    future_action = build_future_action_map(ids, samples)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(labels)), labels))
    terminal_train_idx = np.asarray([i for i in train_idx if parse_session_step(ids[i]) not in future_action])
    terminal_val_idx = np.asarray([i for i in val_idx if parse_session_step(ids[i]) not in future_action])

    specs = [
        ("all_current_word", current_text, word_logreg(35000, 2.0), train_idx),
        ("all_rich_word_plus", rich_text, word_logreg(60000, 2.0, (1, 3)), train_idx),
        ("terminal_current_word", current_text, word_logreg(25000, 2.0), terminal_train_idx),
        ("terminal_rich_word_plus", rich_text, word_logreg(50000, 2.0, (1, 3)), terminal_train_idx),
        ("all_current_char", current_text, char_logreg(70000, 2.0), train_idx),
        ("terminal_current_char", current_text, char_logreg(50000, 2.0), terminal_train_idx),
        ("all_rich_word_char", rich_text, word_char_logreg(45000, 45000, 2.0), train_idx),
        ("terminal_rich_word_char", rich_text, word_char_logreg(35000, 35000, 2.0), terminal_train_idx),
    ]
    probas = {}
    singles = {}
    for name, text_fn, model, idx in specs:
        step_start = time.time()
        print(f"fit {name} n={len(idx)}", flush=True)
        train_texts = [text_fn(samples[i]) for i in idx]
        val_texts = [text_fn(samples[i]) for i in terminal_val_idx]
        model.fit(train_texts, labels[idx])
        probs = aligned_proba(model, val_texts)
        probas[name] = probs
        pred = np.asarray([ALL_ACTIONS[int(i)] for i in np.argmax(probs, axis=1)])
        singles[name] = {
            **combined_macro(ids, labels, val_idx, terminal_val_idx, future_action, pred),
            "elapsed_sec": round(time.time() - step_start, 2),
        }
        print(name, singles[name]["macro_f1"], singles[name]["terminal_macro_f1"], flush=True)

    print("fit terminal_xgb_gpu", flush=True)
    xgb_start = time.time()
    xgb_probs = xgb_terminal_proba(
        [rich_text(samples[i]) for i in terminal_train_idx],
        labels[terminal_train_idx],
        [rich_text(samples[i]) for i in terminal_val_idx],
    )
    probas["terminal_xgb_gpu"] = xgb_probs
    xgb_pred = np.asarray([ALL_ACTIONS[int(i)] for i in np.argmax(xgb_probs, axis=1)])
    singles["terminal_xgb_gpu"] = {
        **combined_macro(ids, labels, val_idx, terminal_val_idx, future_action, xgb_pred),
        "elapsed_sec": round(time.time() - xgb_start, 2),
    }
    print(
        "terminal_xgb_gpu",
        singles["terminal_xgb_gpu"]["macro_f1"],
        singles["terminal_xgb_gpu"]["terminal_macro_f1"],
        flush=True,
    )

    best_blend, top_blends = random_blend_search(probas, ids, labels, val_idx, terminal_val_idx, future_action)
    base_probs = sum(best_blend["weights"].get(name, 0.0) * probas[name] for name in probas)
    tuned = tune_multipliers(base_probs, ids, labels, val_idx, terminal_val_idx, future_action)

    result = {
        "experiment_id": "slm26-022",
        "description": "Fold-1 terminal candidate sweep with char TF-IDF, richer word features, word+char union, and GPU XGBoost.",
        "val_samples": int(len(val_idx)),
        "terminal_train_samples": int(len(terminal_train_idx)),
        "terminal_val_samples": int(len(terminal_val_idx)),
        "singles": singles,
        "best_blend": best_blend,
        "top_blends": top_blends,
        "tuned_best_blend": tuned,
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()
