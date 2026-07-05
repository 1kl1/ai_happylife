import csv
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline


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


def classification_pack(y_true, y_pred):
    report = classification_report(
        y_true,
        y_pred,
        labels=ALL_ACTIONS,
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
    }


def run():
    start = time.time()
    ids, samples, labels = load_train()
    future_action = build_future_action_map(ids, samples)
    with EXP20.open(encoding="utf-8") as f:
        exp20 = json.load(f)
    blend_weights = exp20["best_blend"]["weights"]
    multipliers = exp20["tuned_best_blend"]["weights"]
    multiplier_vec = np.asarray([float(multipliers.get(action, 1.0)) for action in ALL_ACTIONS])

    specs = [
        ("all_current", current_text, 35000, 2.0, False),
        ("all_rich", rich_text, 45000, 2.0, False),
        ("terminal_current", current_text, 25000, 2.0, True),
        ("terminal_rich", rich_text, 35000, 2.0, True),
    ]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred = np.empty(len(labels), dtype=object)
    covered_by_future = np.zeros(len(labels), dtype=bool)
    fold_rows = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        fold_start = time.time()
        terminal_train_idx = np.asarray([i for i in train_idx if parse_session_step(ids[i]) not in future_action])
        terminal_val_idx = np.asarray([i for i in val_idx if parse_session_step(ids[i]) not in future_action])
        combined_terminal = None

        for name, text_fn, max_features, c_value, terminal_only in specs:
            idx = terminal_train_idx if terminal_only else train_idx
            model = make_model(max_features=max_features, c_value=c_value)
            model.fit([text_fn(samples[i]) for i in idx], labels[idx])
            weight = float(blend_weights.get(name, 0.0))
            if weight <= 0:
                continue
            probs = aligned_proba(model, [text_fn(samples[i]) for i in terminal_val_idx])
            combined_terminal = weight * probs if combined_terminal is None else combined_terminal + weight * probs

        terminal_pred = np.asarray(
            [ALL_ACTIONS[int(i)] for i in np.argmax(combined_terminal * multiplier_vec, axis=1)]
        )
        terminal_map = dict(zip(terminal_val_idx, terminal_pred))

        fold_pred = []
        for i in val_idx:
            pred = future_action.get(parse_session_step(ids[i]))
            if pred is None:
                pred = terminal_map[i]
            else:
                covered_by_future[i] = True
            oof_pred[i] = pred
            fold_pred.append(pred)

        fold_metrics = classification_pack(labels[val_idx], fold_pred)
        fold_terminal_macro = float(f1_score(labels[terminal_val_idx], terminal_pred, average="macro", zero_division=0))
        row = {
            "fold": fold,
            "val_samples": int(len(val_idx)),
            "terminal_val_samples": int(len(terminal_val_idx)),
            "macro_f1": fold_metrics["macro_f1"],
            "terminal_macro_f1": fold_terminal_macro,
            "elapsed_sec": round(time.time() - fold_start, 2),
        }
        fold_rows.append(row)
        print(row, flush=True)

    all_metrics = classification_pack(labels, oof_pred)
    terminal_mask = np.asarray([parse_session_step(sample_id) not in future_action for sample_id in ids])
    result = {
        "experiment_id": "slm26-021",
        "description": "Five-fold OOF robustness check for the fixed slm26-020 terminal ensemble weights and multipliers.",
        "blend_weights_source": str(EXP20),
        "folds": fold_rows,
        "oof_macro_f1": all_metrics["macro_f1"],
        "oof_terminal_macro_f1": float(f1_score(labels[terminal_mask], oof_pred[terminal_mask], average="macro", zero_division=0)),
        "future_rule_coverage": float(covered_by_future.mean()),
        "per_class_f1": all_metrics["per_class_f1"],
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()
