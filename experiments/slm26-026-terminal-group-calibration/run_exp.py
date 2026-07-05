import csv
import json
import re
import time
from collections import Counter, defaultdict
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
EXP23 = ROOT / "experiments" / "slm26-023-oof-weight-retune" / "metrics.json"
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
CACHE_PATH = OUT_DIR / "terminal_oof_cache.npz"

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
N_CLASSES = len(ALL_ACTIONS)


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
            action = label_map.get(sample_id)
            if action is None:
                continue
            ids.append(sample_id)
            samples.append(sample)
            labels.append(ACTION_TO_INT[action])
    return ids, samples, np.asarray(labels, dtype=np.int64)


def build_future_action_map(ids: List[str], samples: List[Dict]) -> Dict[Tuple[str, int], str]:
    future_action = {}
    for sample_id, sample in zip(ids, samples):
        session_id, step = parse_session_step(sample_id)
        actions = assistant_actions(sample)
        if step > 0 and actions:
            future_action[(session_id, step - 1)] = actions[-1]
    return future_action


def make_model(max_features: int) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))),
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


def aligned_proba(model: Pipeline, texts: List[str]) -> np.ndarray:
    raw = model.predict_proba(texts)
    out = np.zeros((len(texts), N_CLASSES), dtype=np.float32)
    for col, label in enumerate(model.classes_):
        out[:, ACTION_TO_INT[str(label)]] = raw[:, col]
    return out


def step_bin(step: int) -> str:
    if step <= 1:
        return "s01"
    if step <= 3:
        return "s02_03"
    if step <= 5:
        return "s04_05"
    if step <= 8:
        return "s06_08"
    if step <= 12:
        return "s09_12"
    return "s13p"


def terminal_group_keys(ids, samples, terminal_indices):
    keys = defaultdict(list)
    for idx in terminal_indices:
        sample_id = ids[int(idx)]
        sample = samples[int(idx)]
        _, step = parse_session_step(sample_id)
        actions = assistant_actions(sample)
        last = actions[-1] if actions else "__none__"
        prev2 = "|".join(actions[-2:]) if len(actions) >= 2 else last
        sb = step_bin(step)
        keys["last_action"].append(last)
        keys["step_bin"].append(sb)
        keys["last_action_step_bin"].append(last + "::" + sb)
        keys["prev2_action"].append(prev2)
    return {name: np.asarray(values, dtype=object) for name, values in keys.items()}


def build_or_load_oof(ids, samples, labels, future_action):
    terminal_indices = np.asarray(
        [i for i, sample_id in enumerate(ids) if parse_session_step(sample_id) not in future_action],
        dtype=np.int64,
    )
    names = ["all_current", "all_rich", "terminal_current", "terminal_rich"]
    if CACHE_PATH.exists():
        cache = np.load(CACHE_PATH, allow_pickle=True)
        return {
            "terminal_indices": cache["terminal_indices"],
            "terminal_fold": cache["terminal_fold"],
            "oof_probas": cache["oof_probas"],
            "model_names": [str(x) for x in cache["model_names"]],
        }

    start = time.time()
    terminal_pos = {int(idx): pos for pos, idx in enumerate(terminal_indices)}
    oof_probas = np.zeros((len(terminal_indices), len(names), N_CLASSES), dtype=np.float32)
    terminal_fold = np.zeros(len(terminal_indices), dtype=np.int32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (train_idx, val_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        fold_start = time.time()
        terminal_train_idx = np.asarray(
            [i for i in train_idx if parse_session_step(ids[int(i)]) not in future_action],
            dtype=np.int64,
        )
        terminal_val_idx = np.asarray(
            [i for i in val_idx if parse_session_step(ids[int(i)]) not in future_action],
            dtype=np.int64,
        )
        specs = [
            ("all_current", current_text, 35000, train_idx),
            ("all_rich", rich_text, 45000, train_idx),
            ("terminal_current", current_text, 25000, terminal_train_idx),
            ("terminal_rich", rich_text, 35000, terminal_train_idx),
        ]
        for model_name, text_fn, max_features, idx in specs:
            print(f"fold {fold} fit {model_name} n={len(idx)}", flush=True)
            model = make_model(max_features=max_features)
            model.fit([text_fn(samples[int(i)]) for i in idx], [ALL_ACTIONS[int(labels[int(i)])] for i in idx])
            probs = aligned_proba(model, [text_fn(samples[int(i)]) for i in terminal_val_idx])
            slot = names.index(model_name)
            for row_idx, sample_idx in enumerate(terminal_val_idx):
                pos = terminal_pos[int(sample_idx)]
                oof_probas[pos, slot, :] = probs[row_idx]
                terminal_fold[pos] = fold
        print(f"fold {fold} done in {time.time() - fold_start:.1f}s", flush=True)

    np.savez_compressed(
        CACHE_PATH,
        terminal_indices=terminal_indices,
        terminal_fold=terminal_fold,
        oof_probas=oof_probas,
        model_names=np.asarray(names, dtype=object),
    )
    print(f"saved cache {CACHE_PATH} in {time.time() - start:.1f}s", flush=True)
    return {
        "terminal_indices": terminal_indices,
        "terminal_fold": terminal_fold,
        "oof_probas": oof_probas,
        "model_names": names,
    }


def policy_scores(oof_probas, weights_dict, multipliers_dict, model_names):
    weights = np.asarray([float(weights_dict.get(name, 0.0)) for name in model_names], dtype=np.float64)
    weights = weights / max(weights.sum(), 1e-12)
    multipliers = np.asarray([float(multipliers_dict.get(action, 1.0)) for action in ALL_ACTIONS], dtype=np.float64)
    return np.tensordot(oof_probas, weights, axes=([1], [0])) * multipliers


def names_from_int(pred_int):
    return np.asarray([ALL_ACTIONS[int(i)] for i in pred_int], dtype=object)


def full_predictions(ids, labels, future_action, terminal_indices, terminal_pred_int):
    terminal_by_idx = {int(idx): ALL_ACTIONS[int(pred)] for idx, pred in zip(terminal_indices, terminal_pred_int)}
    preds = []
    for i, sample_id in enumerate(ids):
        pred = terminal_by_idx.get(i)
        if pred is None:
            pred = future_action.get(parse_session_step(sample_id))
        preds.append(pred)
    return np.asarray(preds, dtype=object)


def full_metrics(ids, labels, future_action, terminal_indices, terminal_pred_int):
    y_true = names_from_int(labels)
    y_pred = full_predictions(ids, labels, future_action, terminal_indices, terminal_pred_int)
    report = classification_report(
        y_true,
        y_pred,
        labels=ALL_ACTIONS,
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    term_true = labels[terminal_indices]
    term_pred = np.asarray(terminal_pred_int, dtype=np.int64)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "terminal_macro_f1": float(f1_score(term_true, term_pred, average="macro", zero_division=0)),
        "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
    }


def present_macro(y_true, y_pred):
    labels_present = sorted(set(int(x) for x in y_true) | set(int(x) for x in y_pred))
    return float(f1_score(y_true, y_pred, labels=labels_present, average="macro", zero_division=0))


def candidate_predictions(oof_probas, model_names, exp20, exp23):
    candidates = {}
    fixed_scores = policy_scores(
        oof_probas,
        exp20["best_blend"]["weights"],
        exp20["tuned_best_blend"]["weights"],
        model_names,
    )
    candidates["fixed_slm26_020"] = np.argmax(fixed_scores, axis=1)
    no_mult_scores = policy_scores(
        oof_probas,
        exp20["best_blend"]["weights"],
        {action: 1.0 for action in ALL_ACTIONS},
        model_names,
    )
    candidates["fixed_weights_no_multipliers"] = np.argmax(no_mult_scores, axis=1)
    if exp23:
        tuned = exp23["final_oof_tuned_policy"]["policy"]
        tuned_scores = policy_scores(oof_probas, tuned["weights"], tuned["multipliers"], model_names)
        candidates["slm26_023_oof_tuned"] = np.argmax(tuned_scores, axis=1)
    for slot, name in enumerate(model_names):
        candidates[name] = np.argmax(oof_probas[:, slot, :], axis=1)
    return candidates, fixed_scores


def nested_group_candidate_selection(labels, terminal_indices, terminal_fold, group_keys, candidates):
    y_term = labels[terminal_indices]
    results = {}
    for group_name, keys in group_keys.items():
        for min_count in (40, 80, 140, 240):
            for metric_name in ("accuracy", "present_macro"):
                pred = np.array(candidates["fixed_slm26_020"], copy=True)
                selected_counts = Counter()
                for fold in range(1, 6):
                    train_mask = terminal_fold != fold
                    val_mask = terminal_fold == fold
                    for key in sorted(set(keys[val_mask])):
                        group_train = train_mask & (keys == key)
                        group_val = val_mask & (keys == key)
                        if int(group_train.sum()) < min_count:
                            continue
                        best_name = "fixed_slm26_020"
                        best_score = -1.0
                        for cand_name, cand_pred in candidates.items():
                            if metric_name == "accuracy":
                                score = float(np.mean(cand_pred[group_train] == y_term[group_train]))
                            else:
                                score = present_macro(y_term[group_train], cand_pred[group_train])
                            if score > best_score:
                                best_score = score
                                best_name = cand_name
                        # Add a majority-label policy for highly predictable groups.
                        majority_label, _ = Counter(y_term[group_train].tolist()).most_common(1)[0]
                        majority_pred = np.full(int(group_train.sum()), majority_label, dtype=np.int64)
                        if metric_name == "accuracy":
                            majority_score = float(np.mean(majority_pred == y_term[group_train]))
                        else:
                            majority_score = present_macro(y_term[group_train], majority_pred)
                        if majority_score > best_score:
                            best_name = "__majority__"
                            best_score = majority_score
                        if best_name == "__majority__":
                            pred[group_val] = majority_label
                        else:
                            pred[group_val] = candidates[best_name][group_val]
                        selected_counts[best_name] += int(group_val.sum())
                results[f"{group_name}|min={min_count}|metric={metric_name}"] = {
                    "terminal_pred_int": pred,
                    "selected_counts": dict(selected_counts),
                }
    return results


def build_ratio_table(y_term, keys, train_mask, smooth):
    global_counts = np.bincount(y_term[train_mask], minlength=N_CLASSES).astype(np.float64)
    global_prior = (global_counts + smooth) / (global_counts.sum() + smooth * N_CLASSES)
    ratios = {}
    for key in set(keys[train_mask]):
        mask = train_mask & (keys == key)
        counts = np.bincount(y_term[mask], minlength=N_CLASSES).astype(np.float64)
        group_prior = (counts + smooth) / (counts.sum() + smooth * N_CLASSES)
        ratios[key] = group_prior / np.maximum(global_prior, 1e-12)
    return ratios


def nested_group_prior_adjustment(labels, terminal_indices, terminal_fold, group_keys, base_scores):
    y_term = labels[terminal_indices]
    results = {}
    beta_grid = [0.15, 0.3, 0.5, 0.75, 1.0, 1.3]
    for group_name, keys in group_keys.items():
        for smooth in (2.0, 5.0, 15.0, 40.0, 100.0):
            pred = np.zeros(len(y_term), dtype=np.int64)
            betas = []
            for fold in range(1, 6):
                train_mask = terminal_fold != fold
                val_mask = terminal_fold == fold
                ratio_table = build_ratio_table(y_term, keys, train_mask, smooth)
                best_beta = 0.0
                best_score = -1.0
                for beta in beta_grid:
                    adjusted_train = np.array(base_scores[train_mask], copy=True)
                    train_keys = keys[train_mask]
                    for row, key in enumerate(train_keys):
                        adjusted_train[row] *= np.power(ratio_table.get(key, np.ones(N_CLASSES)), beta)
                    train_pred = np.argmax(adjusted_train, axis=1)
                    score = float(f1_score(y_term[train_mask], train_pred, average="macro", zero_division=0))
                    if score > best_score:
                        best_score = score
                        best_beta = beta
                adjusted_val = np.array(base_scores[val_mask], copy=True)
                val_keys = keys[val_mask]
                for row, key in enumerate(val_keys):
                    adjusted_val[row] *= np.power(ratio_table.get(key, np.ones(N_CLASSES)), best_beta)
                pred[val_mask] = np.argmax(adjusted_val, axis=1)
                betas.append(float(best_beta))
            results[f"{group_name}|smooth={smooth}"] = {
                "terminal_pred_int": pred,
                "fold_betas": betas,
            }
    return results


def run():
    start = time.time()
    ids, samples, labels = load_train()
    future_action = build_future_action_map(ids, samples)
    cache = build_or_load_oof(ids, samples, labels, future_action)
    terminal_indices = cache["terminal_indices"]
    terminal_fold = cache["terminal_fold"]
    oof_probas = cache["oof_probas"]
    model_names = cache["model_names"]
    group_keys = terminal_group_keys(ids, samples, terminal_indices)

    with EXP20.open(encoding="utf-8") as f:
        exp20 = json.load(f)
    exp23 = None
    if EXP23.exists():
        with EXP23.open(encoding="utf-8") as f:
            exp23 = json.load(f)

    candidates, fixed_scores = candidate_predictions(oof_probas, model_names, exp20, exp23)
    single_metrics = {
        name: full_metrics(ids, labels, future_action, terminal_indices, pred)
        for name, pred in candidates.items()
    }

    group_candidate_rows = {}
    for name, row in nested_group_candidate_selection(
        labels, terminal_indices, terminal_fold, group_keys, candidates
    ).items():
        group_candidate_rows[name] = {
            **full_metrics(ids, labels, future_action, terminal_indices, row["terminal_pred_int"]),
            "selected_counts": row["selected_counts"],
        }

    group_prior_rows = {}
    for name, row in nested_group_prior_adjustment(
        labels, terminal_indices, terminal_fold, group_keys, fixed_scores
    ).items():
        group_prior_rows[name] = {
            **full_metrics(ids, labels, future_action, terminal_indices, row["terminal_pred_int"]),
            "fold_betas": row["fold_betas"],
        }

    all_rows = []
    for kind, rows in (("single", single_metrics), ("group_candidate", group_candidate_rows), ("group_prior", group_prior_rows)):
        for name, metrics in rows.items():
            all_rows.append({"kind": kind, "name": name, "macro_f1": metrics["macro_f1"], "terminal_macro_f1": metrics["terminal_macro_f1"]})
    top_rows = sorted(all_rows, key=lambda x: x["macro_f1"], reverse=True)[:20]
    result = {
        "experiment_id": "slm26-026",
        "description": "Terminal OOF cache plus nested last-action/step group calibration over the fixed terminal ensemble.",
        "terminal_samples": int(len(terminal_indices)),
        "future_rule_coverage": float(1.0 - len(terminal_indices) / len(labels)),
        "model_names": model_names,
        "single_metrics": single_metrics,
        "top_rows": top_rows,
        "group_candidate_best": sorted(
            (
                {"name": name, "macro_f1": row["macro_f1"], "terminal_macro_f1": row["terminal_macro_f1"], "selected_counts": row["selected_counts"]}
                for name, row in group_candidate_rows.items()
            ),
            key=lambda x: x["macro_f1"],
            reverse=True,
        )[:10],
        "group_prior_best": sorted(
            (
                {"name": name, "macro_f1": row["macro_f1"], "terminal_macro_f1": row["terminal_macro_f1"], "fold_betas": row["fold_betas"]}
                for name, row in group_prior_rows.items()
            ),
            key=lambda x: x["macro_f1"],
            reverse=True,
        )[:10],
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"top_rows": top_rows[:8], "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    run()
