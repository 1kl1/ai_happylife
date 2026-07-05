import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold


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


def load_train() -> Tuple[List[str], List[Dict], List[str]]:
    with (DATA_DIR / "train_labels.csv").open(newline="", encoding="utf-8") as f:
        label_map = {row["id"]: row["action"] for row in csv.DictReader(f)}
    ids: List[str] = []
    samples: List[Dict] = []
    labels: List[str] = []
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
    return ids, samples, labels


def build_future_action_map(ids: List[str], samples: List[Dict]) -> Dict[Tuple[str, int], str]:
    by_key = {parse_session_step(sample_id): sample for sample_id, sample in zip(ids, samples)}
    future_action: Dict[Tuple[str, int], str] = {}
    for (session_id, step), sample in by_key.items():
        if step <= 0:
            continue
        actions = assistant_actions(sample)
        if actions:
            future_action[(session_id, step - 1)] = actions[-1]
    return future_action


def step_prior_fallback(train_indices: np.ndarray, ids: List[str], labels: List[str]):
    global_counts = Counter(labels[i] for i in train_indices)
    global_fallback = global_counts.most_common(1)[0][0]
    by_step = defaultdict(Counter)
    for i in train_indices:
        _, step = parse_session_step(ids[i])
        by_step[step][labels[i]] += 1

    def predict(i: int) -> str:
        _, step = parse_session_step(ids[i])
        if by_step[step]:
            return by_step[step].most_common(1)[0][0]
        return global_fallback

    return predict


def evaluate():
    ids, samples, labels = load_train()
    y = np.asarray(labels)
    future_action = build_future_action_map(ids, samples)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(y)), y))
    fallback = step_prior_fallback(train_idx, ids, labels)

    preds: List[str] = []
    covered = 0
    covered_correct = 0
    for i in val_idx:
        session_id, step = parse_session_step(ids[i])
        pred = future_action.get((session_id, step))
        if pred:
            covered += 1
            covered_correct += int(pred == labels[i])
        else:
            pred = fallback(i)
        preds.append(pred)

    report = classification_report(
        [labels[i] for i in val_idx],
        preds,
        labels=ALL_ACTIONS,
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    result = {
        "experiment_id": "slm26-017",
        "description": "Transductive future-history rule: step t+1 history reveals step t assistant action; fallback uses train-fold step-index priors.",
        "val_samples": int(len(val_idx)),
        "future_rule_coverage": covered / len(val_idx),
        "future_rule_covered_accuracy": covered_correct / max(1, covered),
        "macro_f1": float(f1_score([labels[i] for i in val_idx], preds, average="macro", zero_division=0)),
        "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    evaluate()
