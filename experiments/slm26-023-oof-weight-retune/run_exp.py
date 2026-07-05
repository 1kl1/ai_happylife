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
    for col, label in enumerate(model.classes_):
        out[:, ACTION_TO_INT[str(label)]] = raw[:, col]
    return out


def policy_predict(probas: np.ndarray, weights: np.ndarray, multipliers: np.ndarray) -> np.ndarray:
    combined = np.tensordot(probas, weights, axes=([1], [0]))
    return np.argmax(combined * multipliers, axis=1)


def make_full_predictions(ids, labels, future_action, terminal_indices, terminal_pred_int):
    terminal_pred_by_idx = {
        int(idx): ALL_ACTIONS[int(pred)] for idx, pred in zip(terminal_indices, terminal_pred_int)
    }
    preds = []
    for i, sample_id in enumerate(ids):
        pred = future_action.get(parse_session_step(sample_id))
        if pred is None:
            pred = terminal_pred_by_idx[i]
        preds.append(pred)
    return np.asarray(preds, dtype=object)


def full_metrics(labels, preds):
    report = classification_report(
        labels,
        preds,
        labels=ALL_ACTIONS,
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
    }


def search_policy(probas, y_term, names, seed_weights, seed_multipliers, n_trials, rng):
    seed_w = np.asarray([float(seed_weights.get(name, 0.0)) for name in names], dtype=np.float64)
    if seed_w.sum() <= 0:
        seed_w = np.ones(len(names), dtype=np.float64) / len(names)
    else:
        seed_w = seed_w / seed_w.sum()
    seed_m = np.asarray([float(seed_multipliers.get(action, 1.0)) for action in ALL_ACTIONS], dtype=np.float64)
    seed_m = seed_m / seed_m.mean()

    best = None
    candidates = [(seed_w, seed_m), (seed_w, np.ones(len(ALL_ACTIONS)))]
    for alpha in (0.35, 0.7, 1.4):
        for _ in range(n_trials // 3):
            weights = rng.dirichlet(np.ones(len(names)) * alpha)
            sigma = rng.choice([0.0, 0.2, 0.45, 0.7])
            multipliers = np.exp(rng.normal(0.0, sigma, len(ALL_ACTIONS)))
            multipliers = multipliers / multipliers.mean()
            candidates.append((weights, multipliers))

    for weights, multipliers in candidates:
        pred_int = policy_predict(probas, weights, multipliers)
        pred = np.asarray([ALL_ACTIONS[int(i)] for i in pred_int])
        score = float(f1_score(y_term, pred, average="macro", zero_division=0))
        if best is None or score > best["terminal_macro_f1"]:
            best = {
                "terminal_macro_f1": score,
                "weights": {name: float(weight) for name, weight in zip(names, weights)},
                "multipliers": {action: float(value) for action, value in zip(ALL_ACTIONS, multipliers)},
            }
    return best


def evaluate_policy(ids, labels, future_action, terminal_indices, probas, weights_dict, multipliers_dict, names):
    weights = np.asarray([float(weights_dict.get(name, 0.0)) for name in names], dtype=np.float64)
    weights = weights / max(weights.sum(), 1e-12)
    multipliers = np.asarray([float(multipliers_dict.get(action, 1.0)) for action in ALL_ACTIONS])
    pred_int = policy_predict(probas, weights, multipliers)
    pred = make_full_predictions(ids, labels, future_action, terminal_indices, pred_int)
    term_labels = labels[terminal_indices]
    term_pred = np.asarray([ALL_ACTIONS[int(i)] for i in pred_int])
    return {
        **full_metrics(labels, pred),
        "terminal_macro_f1": float(f1_score(term_labels, term_pred, average="macro", zero_division=0)),
    }


def run():
    start = time.time()
    ids, samples, labels = load_train()
    future_action = build_future_action_map(ids, samples)
    terminal_indices = np.asarray([i for i, sample_id in enumerate(ids) if parse_session_step(sample_id) not in future_action])
    terminal_pos = {int(idx): pos for pos, idx in enumerate(terminal_indices)}

    names = ["all_current", "all_rich", "terminal_current", "terminal_rich"]
    oof_probas = np.zeros((len(terminal_indices), len(names), len(ALL_ACTIONS)), dtype=np.float64)
    terminal_fold = np.zeros(len(terminal_indices), dtype=np.int32)
    folds = []

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        fold_start = time.time()
        terminal_train_idx = np.asarray([i for i in train_idx if parse_session_step(ids[i]) not in future_action])
        terminal_val_idx = np.asarray([i for i in val_idx if parse_session_step(ids[i]) not in future_action])
        specs = [
            ("all_current", current_text, 35000, train_idx),
            ("all_rich", rich_text, 45000, train_idx),
            ("terminal_current", current_text, 25000, terminal_train_idx),
            ("terminal_rich", rich_text, 35000, terminal_train_idx),
        ]
        for model_name, text_fn, max_features, idx in specs:
            print(f"fold {fold} fit {model_name} n={len(idx)}", flush=True)
            model = make_model(max_features=max_features)
            model.fit([text_fn(samples[i]) for i in idx], labels[idx])
            probs = aligned_proba(model, [text_fn(samples[i]) for i in terminal_val_idx])
            model_slot = names.index(model_name)
            for row_idx, sample_idx in enumerate(terminal_val_idx):
                oof_probas[terminal_pos[int(sample_idx)], model_slot, :] = probs[row_idx]
                terminal_fold[terminal_pos[int(sample_idx)]] = fold
        folds.append(
            {
                "fold": fold,
                "terminal_val_samples": int(len(terminal_val_idx)),
                "elapsed_sec": round(time.time() - fold_start, 2),
            }
        )

    with EXP20.open(encoding="utf-8") as f:
        exp20 = json.load(f)
    seed_weights = exp20["best_blend"]["weights"]
    seed_multipliers = exp20["tuned_best_blend"]["weights"]
    fixed = evaluate_policy(
        ids, labels, future_action, terminal_indices, oof_probas, seed_weights, seed_multipliers, names
    )

    rng = np.random.default_rng(20260703)
    nested_pred_int = np.zeros(len(terminal_indices), dtype=np.int64)
    nested_rows = []
    for fold in range(1, 6):
        train_mask = terminal_fold != fold
        val_mask = terminal_fold == fold
        tuned = search_policy(
            oof_probas[train_mask],
            labels[terminal_indices][train_mask],
            names,
            seed_weights,
            seed_multipliers,
            n_trials=3500,
            rng=rng,
        )
        weights = np.asarray([tuned["weights"][name] for name in names])
        multipliers = np.asarray([tuned["multipliers"][action] for action in ALL_ACTIONS])
        nested_pred_int[val_mask] = policy_predict(oof_probas[val_mask], weights, multipliers)
        val_pred = np.asarray([ALL_ACTIONS[int(i)] for i in nested_pred_int[val_mask]])
        nested_rows.append(
            {
                "fold": fold,
                "terminal_macro_f1": float(
                    f1_score(labels[terminal_indices][val_mask], val_pred, average="macro", zero_division=0)
                ),
                "policy": tuned,
            }
        )

    nested_full_pred = make_full_predictions(ids, labels, future_action, terminal_indices, nested_pred_int)
    nested = {
        **full_metrics(labels, nested_full_pred),
        "terminal_macro_f1": float(
            f1_score(
                labels[terminal_indices],
                np.asarray([ALL_ACTIONS[int(i)] for i in nested_pred_int]),
                average="macro",
                zero_division=0,
            )
        ),
        "folds": nested_rows,
    }

    final_policy = search_policy(
        oof_probas,
        labels[terminal_indices],
        names,
        seed_weights,
        seed_multipliers,
        n_trials=12000,
        rng=rng,
    )
    final_eval = evaluate_policy(
        ids,
        labels,
        future_action,
        terminal_indices,
        oof_probas,
        final_policy["weights"],
        final_policy["multipliers"],
        names,
    )

    result = {
        "experiment_id": "slm26-023",
        "description": "OOF retuning of the existing four terminal LogReg ensemble weights and class multipliers.",
        "folds": folds,
        "fixed_slm26_020_policy": fixed,
        "nested_tuned_policy": nested,
        "final_oof_tuned_policy": {"policy": final_policy, **final_eval},
        "future_rule_coverage": float(1.0 - len(terminal_indices) / len(labels)),
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    run()
