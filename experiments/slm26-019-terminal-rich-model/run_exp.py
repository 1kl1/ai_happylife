import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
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
MODEL_PATH = MODEL_DIR / "terminal_rich_logreg.pkl"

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


def make_model() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=45000, ngram_range=(1, 2))),
            (
                "clf",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    n_jobs=-1,
                    C=2.0,
                    random_state=42,
                ),
            ),
        ]
    )


def combined_predictions(ids, labels, val_idx, terminal_val_idx, future_action, terminal_preds):
    terminal_map = dict(zip(terminal_val_idx, terminal_preds))
    preds = []
    for i in val_idx:
        pred = future_action.get(parse_session_step(ids[i]))
        if pred is None:
            pred = terminal_map[i]
        preds.append(pred)
    return preds


def evaluate_and_train_final():
    ids, samples, labels = load_train()
    future_action = build_future_action_map(ids, samples)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(labels)), labels))
    terminal_val_idx = [i for i in val_idx if parse_session_step(ids[i]) not in future_action]

    model = make_model()
    model.fit([rich_text(samples[i]) for i in train_idx], labels[train_idx])
    terminal_preds = model.predict([rich_text(samples[i]) for i in terminal_val_idx])
    preds = combined_predictions(ids, labels, val_idx, terminal_val_idx, future_action, terminal_preds)
    report = classification_report(
        labels[val_idx],
        preds,
        labels=ALL_ACTIONS,
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )

    final_model = make_model()
    final_model.fit([rich_text(sample) for sample in samples], labels)
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)

    result = {
        "experiment_id": "slm26-019",
        "description": "Future-history rule with rich-text LogisticRegression fallback for terminal rows.",
        "val_samples": int(len(val_idx)),
        "terminal_val_samples": int(len(terminal_val_idx)),
        "macro_f1": float(f1_score(labels[val_idx], preds, average="macro", zero_division=0)),
        "terminal_macro_f1": float(f1_score(labels[terminal_val_idx], terminal_preds, average="macro", zero_division=0)),
        "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
        "final_model_path": str(MODEL_PATH),
        "final_model_size_mb": round(MODEL_PATH.stat().st_size / 1024 / 1024, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    evaluate_and_train_final()
