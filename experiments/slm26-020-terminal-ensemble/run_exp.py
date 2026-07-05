import csv
import json
import re
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "model"
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
ENSEMBLE_PATH = MODEL_DIR / "terminal_ensemble_logreg.joblib"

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
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    open_files = ws.get("open_files", []) or []
    parts.append(
        "meta "
        f"tier={meta.get('user_tier')} "
        f"lang={meta.get('language_pref')} "
        f"ci={ws.get('last_ci_status')} "
        f"dirty={ws.get('git_dirty')} "
        f"turn={meta.get('turn_index')} "
        f"files={' '.join(str(f) for f in open_files[:8])}"
    )
    for item in (sample.get("history", []) or [])[-6:]:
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


def make_model(max_features: int, c_value: float = 2.0) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))),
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


def aligned_proba(model: Pipeline, texts: List[str]) -> np.ndarray:
    raw = model.predict_proba(texts)
    out = np.zeros((len(texts), len(ALL_ACTIONS)), dtype=np.float64)
    class_to_idx = {label: idx for idx, label in enumerate(ALL_ACTIONS)}
    for col, label in enumerate(model.classes_):
        out[:, class_to_idx[str(label)]] = raw[:, col]
    return out


def combined_metrics(ids, labels, val_idx, terminal_val_idx, future_action, terminal_preds):
    terminal_map = dict(zip(terminal_val_idx, terminal_preds))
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
        "terminal_macro_f1": float(f1_score(labels[terminal_val_idx], terminal_preds, average="macro", zero_division=0)),
        "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
    }


def blend_grid(probas: Dict[str, np.ndarray], labels, ids, val_idx, terminal_val_idx, future_action):
    names = list(probas)
    best = None
    candidates = []
    # Sparse simplex grid, enough to see whether diversity helps without a long search.
    for raw in product(range(5), repeat=len(names)):
        if sum(raw) == 0:
            continue
        weights = np.asarray(raw, dtype=np.float64)
        weights = weights / weights.sum()
        combined = sum(weights[i] * probas[names[i]] for i in range(len(names)))
        preds = np.asarray([ALL_ACTIONS[int(i)] for i in np.argmax(combined, axis=1)])
        metrics = combined_metrics(ids, labels, val_idx, terminal_val_idx, future_action, preds)
        row = {"weights": {names[i]: float(weights[i]) for i in range(len(names))}, **metrics}
        candidates.append(row)
        if best is None or metrics["macro_f1"] > best["macro_f1"]:
            best = row
    candidates = sorted(candidates, key=lambda x: x["macro_f1"], reverse=True)[:10]
    return best, candidates


def tune_multipliers(base_probs, labels, ids, val_idx, terminal_val_idx, future_action):
    y_term = labels[terminal_val_idx]

    def loss(weights):
        scaled = base_probs * np.asarray(weights)
        preds = np.asarray([ALL_ACTIONS[int(i)] for i in np.argmax(scaled, axis=1)])
        return -f1_score(y_term, preds, average="macro", zero_division=0)

    res = minimize(loss, np.ones(len(ALL_ACTIONS)), method="Powell", options={"maxiter": 100, "disp": False})
    weights = np.maximum(res.x, 1e-4)
    weights = weights / weights.mean()
    preds = np.asarray([ALL_ACTIONS[int(i)] for i in np.argmax(base_probs * weights, axis=1)])
    metrics = combined_metrics(ids, labels, val_idx, terminal_val_idx, future_action, preds)
    return {
        "weights": {label: float(weight) for label, weight in zip(ALL_ACTIONS, weights)},
        **metrics,
    }


def train_model(spec, samples, labels, train_indices):
    name, text_fn, max_features, c_value = spec
    model = make_model(max_features=max_features, c_value=c_value)
    model.fit([text_fn(samples[i]) for i in train_indices], labels[train_indices])
    return name, model


def evaluate_and_train_final():
    ids, samples, labels = load_train()
    future_action = build_future_action_map(ids, samples)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(labels)), labels))
    terminal_train_idx = np.asarray([i for i in train_idx if parse_session_step(ids[i]) not in future_action])
    terminal_val_idx = np.asarray([i for i in val_idx if parse_session_step(ids[i]) not in future_action])

    specs = [
        ("all_current", current_text, 35000, 2.0, train_idx),
        ("all_rich", rich_text, 45000, 2.0, train_idx),
        ("terminal_current", current_text, 25000, 2.0, terminal_train_idx),
        ("terminal_rich", rich_text, 35000, 2.0, terminal_train_idx),
    ]

    fitted = {}
    probas = {}
    for name, text_fn, max_features, c_value, idx in specs:
        print(f"fit {name} n={len(idx)}")
        _, model = train_model((name, text_fn, max_features, c_value), samples, labels, idx)
        fitted[name] = model
        probas[name] = aligned_proba(model, [text_fn(samples[i]) for i in terminal_val_idx])

    single = {}
    for name, probs in probas.items():
        preds = np.asarray([ALL_ACTIONS[int(i)] for i in np.argmax(probs, axis=1)])
        single[name] = combined_metrics(ids, labels, val_idx, terminal_val_idx, future_action, preds)

    best_blend, top_blends = blend_grid(probas, labels, ids, val_idx, terminal_val_idx, future_action)
    best_probs = sum(best_blend["weights"][name] * probas[name] for name in probas)
    tuned = tune_multipliers(best_probs, labels, ids, val_idx, terminal_val_idx, future_action)

    # Train final full-data ensemble with the same model definitions.
    final_models = {}
    full_indices = np.arange(len(labels))
    full_terminal_indices = np.asarray([i for i in full_indices if parse_session_step(ids[i]) not in future_action])
    for name, text_fn, max_features, c_value, _ in specs:
        idx = full_terminal_indices if name.startswith("terminal_") else full_indices
        print(f"fit final {name} n={len(idx)}")
        _, model = train_model((name, text_fn, max_features, c_value), samples, labels, idx)
        final_models[name] = model

    artifact = {
        "models": final_models,
        "weights": best_blend["weights"],
        "multipliers": tuned["weights"],
        "actions": ALL_ACTIONS,
        "text_modes": {
            "all_current": "current",
            "all_rich": "rich",
            "terminal_current": "current",
            "terminal_rich": "rich",
        },
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(artifact, ENSEMBLE_PATH)

    result = {
        "experiment_id": "slm26-020",
        "description": "Future-history rule with terminal probability ensemble over current/rich all-row and terminal-only LogReg models.",
        "val_samples": int(len(val_idx)),
        "terminal_train_samples": int(len(terminal_train_idx)),
        "terminal_val_samples": int(len(terminal_val_idx)),
        "single": single,
        "best_blend": best_blend,
        "top_blends": top_blends,
        "tuned_best_blend": tuned,
        "final_artifact_path": str(ENSEMBLE_PATH),
        "final_artifact_size_mb": round(ENSEMBLE_PATH.stat().st_size / 1024 / 1024, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    evaluate_and_train_final()
