"""[exp-11] Minority-class text augmentation quick validation.

Goal:
    Test whether action-specific text augmentation helps Macro-F1 for minority
    classes without contaminating validation folds.

This script compares two models on the same StratifiedKFold fold:
    1. baseline: exp-10 feature stack without augmentation
    2. augmented: training fold only, with extra synthetic text variants for
       minority classes such as web_search and lint_or_typecheck

It is intentionally a quick experiment. Use --full-features and higher
--n-estimators only after the quick check shows a positive delta.
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))


ALL_ACTIONS = [
    "apply_patch", "ask_user", "edit_file", "glob_pattern", "grep_search",
    "lint_or_typecheck", "list_directory", "plan_task", "read_file",
    "respond_only", "run_bash", "run_tests", "web_search", "write_file"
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

DEFAULT_TARGET_AUGMENT_CLASSES = {
    "web_search": [
        "need external docs online web search browser url reference",
        "look up latest documentation api docs internet source",
        "verify from official website search web current information",
    ],
    "write_file": [
        "create new file write file save content generate artifact",
        "new file should be written to disk with this content",
    ],
    "lint_or_typecheck": [
        "run lint typecheck mypy eslint tsc static analysis",
        "check syntax type errors lint failure compile diagnostics",
    ],
    "plan_task": [
        "make plan break down steps strategy todo roadmap",
        "think through approach before editing implementation plan",
    ],
    "ask_user": [
        "ask user clarify requirement choose option confirm preference",
        "need user input question before proceeding which one",
    ],
    "list_directory": [
        "list directory files folders ls tree inspect workspace",
        "show files in folder enumerate directory contents",
    ],
}

CONSERVATIVE_TARGET_AUGMENT_CLASSES = {
    "write_file": DEFAULT_TARGET_AUGMENT_CLASSES["write_file"],
    "plan_task": DEFAULT_TARGET_AUGMENT_CLASSES["plan_task"],
}


def extract_enriched_text(obj):
    parts = []
    history = obj.get("history", [])
    act_seq = [h.get("name", "") for h in history if h.get("role") == "assistant_action"]
    if act_seq:
        parts.append(f"full_action_trajectory {' '.join(act_seq)}")

    for h in history[-4:]:
        role = h.get("role", "")
        if role == "user":
            content = h.get("content", "")
            if content:
                parts.append(f"prev_user_say {content}")
        elif role == "assistant_action":
            act_name = h.get("name", "")
            act_res = h.get("result_summary", "")
            parts.append(f"prev_act_was {act_name} {act_res}")

    curr = obj.get("current_prompt", "")
    if curr:
        parts.append(f"curr_prompt {curr}")
    return " ".join(parts)


def extract_meta_features(obj, enriched_text):
    meta = obj.get("session_meta", {})
    ws = meta.get("workspace", {})
    history = obj.get("history", [])

    turn_index = meta.get("turn_index", 0)
    elapsed_sec = meta.get("elapsed_session_sec", 0)
    budget = meta.get("budget_tokens_remaining", 0)
    loc = ws.get("loc", 0)
    git_dirty = int(ws.get("git_dirty", False))

    open_files = ws.get("open_files", [])
    num_open_files = len(open_files)
    has_test_file = int(any("test" in f.lower() or "spec" in f.lower() for f in open_files))
    has_py_file = int(any(f.endswith(".py") for f in open_files))
    has_config_file = int(any(f.endswith(".toml") or f.endswith(".yaml") or f.endswith(".json") for f in open_files))

    ci_status = ws.get("last_ci_status", "none")
    ci_failed = int(ci_status == "failed")
    ci_passed = int(ci_status == "passed")

    past_actions = [h.get("name") for h in history if h.get("role") == "assistant_action"]
    num_past_acts = len(past_actions)
    last_act = past_actions[-1] if past_actions else "none"
    last_act_onehot = [int(last_act == a) for a in ALL_ACTIONS]

    num_read_acts = sum(1 for a in past_actions if a in ("read_file", "grep_search", "list_directory", "glob_pattern"))
    num_edit_acts = sum(1 for a in past_actions if a in ("edit_file", "apply_patch", "write_file"))
    num_test_acts = sum(1 for a in past_actions if a in ("run_tests", "run_bash", "lint_or_typecheck"))

    inter_ci_fail_edit = ci_failed * num_edit_acts
    inter_ci_fail_test = ci_failed * num_test_acts

    tier = meta.get("user_tier", "free")
    is_pro = int(tier == "pro")
    is_ent = int(tier == "enterprise")

    regex_counts = [len(p.findall(enriched_text)) for p in REGEX_PATTERNS]
    base_meta = [
        turn_index, elapsed_sec, budget, loc, git_dirty,
        num_open_files, has_test_file, has_py_file, has_config_file,
        ci_failed, ci_passed, is_pro, is_ent,
        num_past_acts, num_read_acts, num_edit_acts, num_test_acts,
        inter_ci_fail_edit, inter_ci_fail_test,
    ]
    return base_meta + last_act_onehot + regex_counts


def load_data(data_dir):
    labels_df = pd.read_csv(os.path.join(data_dir, "train_labels.csv"))
    label_map = dict(zip(labels_df["id"], labels_df["action"]))

    rows = []
    with open(os.path.join(data_dir, "train.jsonl"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sample_id = obj.get("id", "")
            action = label_map.get(sample_id)
            if action is None:
                continue
            text = extract_enriched_text(obj)
            rows.append((sample_id, obj, text, action))
    return rows


def get_augment_classes(strategy):
    if strategy == "conservative":
        return CONSERVATIVE_TARGET_AUGMENT_CLASSES
    return DEFAULT_TARGET_AUGMENT_CLASSES


def make_augmented_text(text, action, rng, variant_idx, augment_classes):
    cues = augment_classes.get(action)
    if not cues:
        return None
    cue = cues[variant_idx % len(cues)]
    styles = [
        f"{text} action_hint_{action} {cue}",
        f"action_hint_{action} {cue} {text}",
        f"{text} minority_signal {action} {cue}",
    ]
    return rng.choice(styles)


def augment_training_rows(rows, train_idx, augment_factor, seed, strategy):
    rng = random.Random(seed)
    augment_classes = get_augment_classes(strategy)
    augmented = [rows[i] for i in train_idx]
    added = Counter()

    for i in train_idx:
        sample_id, obj, text, action = rows[i]
        if action not in augment_classes:
            continue
        for j in range(augment_factor):
            aug_text = make_augmented_text(text, action, rng, j, augment_classes)
            if aug_text:
                augmented.append((f"{sample_id}__aug{j}", obj, aug_text, action))
                added[action] += 1
    return augmented, added


def rows_to_features(rows, classes):
    action_to_idx = {a: i for i, a in enumerate(classes)}
    texts = [r[2] for r in rows]
    metas = [extract_meta_features(r[1], r[2]) for r in rows]
    y = np.array([action_to_idx[r[3]] for r in rows], dtype=np.int64)
    return texts, np.array(metas, dtype=np.float32), y


def vectorize_train_val(train_texts, val_texts, train_meta, val_meta, word_features, char_features):
    scaler = StandardScaler()
    train_meta = scaler.fit_transform(train_meta)
    val_meta = scaler.transform(val_meta)

    tfidf_word = TfidfVectorizer(max_features=word_features, ngram_range=(1, 2))
    Xw_train = tfidf_word.fit_transform(train_texts)
    Xw_val = tfidf_word.transform(val_texts)

    tfidf_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=char_features)
    Xc_train = tfidf_char.fit_transform(train_texts)
    Xc_val = tfidf_char.transform(val_texts)

    X_train = hstack([Xw_train, Xc_train, train_meta]).tocsr()
    X_val = hstack([Xw_val, Xc_val, val_meta]).tocsr()
    return X_train, X_val


def train_and_score(train_rows, val_rows, classes, args, label):
    train_texts, train_meta, y_train = rows_to_features(train_rows, classes)
    val_texts, val_meta, y_val = rows_to_features(val_rows, classes)
    X_train, X_val = vectorize_train_val(
        train_texts,
        val_texts,
        train_meta,
        val_meta,
        args.word_features,
        args.char_features,
    )

    if args.model == "sgd":
        clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=args.sgd_alpha,
            class_weight="balanced",
            max_iter=1000,
            tol=1e-3,
            random_state=args.seed,
            n_jobs=-1,
        )
    else:
        clf = lgb.LGBMClassifier(
            n_estimators=args.n_estimators,
            learning_rate=args.learning_rate,
            num_leaves=args.num_leaves,
            colsample_bytree=0.5,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=12,
            class_weight="balanced",
            n_jobs=-1,
            random_state=args.seed,
            verbose=-1,
        )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_val)
    score = f1_score(y_val, preds, average="macro", zero_division=0)

    print(f"\n[{label}] Macro-F1: {score:.4f}")
    print(classification_report(y_val, preds, target_names=classes, zero_division=0))
    return score


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data")))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--augment-factor", type=int, default=1)
    parser.add_argument("--augment-strategy", choices=("broad", "conservative"), default="broad")
    parser.add_argument("--model", choices=("sgd", "lgbm"), default="sgd")
    parser.add_argument("--sgd-alpha", type=float, default=1e-5)
    parser.add_argument("--n-estimators", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=0.07)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--word-features", type=int, default=6000)
    parser.add_argument("--char-features", type=int, default=4000)
    parser.add_argument("--max-samples", type=int, default=0, help="Use a stratified subset for fast local checks.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    rows = load_data(args.data_dir)
    classes = sorted({r[3] for r in rows})
    y_all = np.array([classes.index(r[3]) for r in rows], dtype=np.int64)

    if args.max_samples and args.max_samples < len(rows):
        keep_idx, _ = train_test_split(
            np.arange(len(rows)),
            train_size=args.max_samples,
            stratify=y_all,
            random_state=args.seed,
        )
        keep_idx = sorted(keep_idx.tolist())
        rows = [rows[i] for i in keep_idx]
        y_all = np.array([classes.index(r[3]) for r in rows], dtype=np.int64)
        print(f"[exp-11] stratified subset enabled: max_samples={args.max_samples:,}")

    print(f"[exp-11] rows={len(rows):,}, classes={len(classes)}")
    print("[exp-11] class distribution:")
    for cls, cnt in Counter(r[3] for r in rows).most_common():
        print(f"  {cls:18s} {cnt:6d}")

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    splits = list(skf.split(np.zeros(len(rows)), y_all))
    train_idx, val_idx = splits[args.fold]

    baseline_train_rows = [rows[i] for i in train_idx]
    val_rows = [rows[i] for i in val_idx]
    aug_train_rows, added = augment_training_rows(rows, train_idx, args.augment_factor, args.seed, args.augment_strategy)

    print(f"\n[exp-11] fold={args.fold}, train={len(baseline_train_rows):,}, val={len(val_rows):,}")
    print(f"[exp-11] augmented train={len(aug_train_rows):,}, strategy={args.augment_strategy}, added={dict(added)}")
    print(
        f"[exp-11] features word={args.word_features}, char={args.char_features}, "
        f"model={args.model}, n_estimators={args.n_estimators}"
    )

    baseline = train_and_score(baseline_train_rows, val_rows, classes, args, "baseline_no_aug")
    augmented = train_and_score(aug_train_rows, val_rows, classes, args, "minority_text_aug")

    print("\n[exp-11] Summary")
    print(f"  baseline_no_aug   {baseline:.4f}")
    print(f"  minority_text_aug {augmented:.4f}")
    print(f"  delta             {augmented - baseline:+.4f}")


if __name__ == "__main__":
    main()
