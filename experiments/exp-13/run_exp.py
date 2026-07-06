"""[exp-13] LightGBM Fold-0 multiplier validation.

This is a submission-oriented follow-up to exp-12. It checks whether probability
multiplier tuning still helps when the classifier is LightGBM, not SGD.

The script compares:
    1. raw argmax probabilities
    2. existing submission/model/post_weights.json
    3. newly tuned validation multipliers

Defaults are intentionally small enough for a local sanity check.
"""

import argparse
import importlib.util
import json
import os
import sys

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
EXP11_PATH = os.path.join(ROOT_DIR, "experiments", "exp-11", "run_exp.py")


def load_exp11():
    spec = importlib.util.spec_from_file_location("exp11_run_exp", EXP11_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_existing_weights(classes, path):
    if not os.path.exists(path):
        return np.ones(len(classes), dtype=np.float64)
    with open(path, encoding="utf-8") as f:
        weights_dict = json.load(f)
    weights = np.array([weights_dict.get(cls, 1.0) for cls in classes], dtype=np.float64)
    return weights / np.mean(weights)


def optimize_multipliers(probs, y_true, maxiter):
    def loss(weights):
        weights = np.maximum(np.asarray(weights), 0.03)
        preds = np.argmax(probs * weights, axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    init = np.ones(probs.shape[1], dtype=np.float64)
    res = minimize(loss, init, method="Powell", options={"maxiter": maxiter, "disp": False})
    weights = np.maximum(res.x, 0.03)
    weights = weights / np.mean(weights)
    return weights, -float(res.fun)


def score_with_weights(probs, y_true, weights):
    preds = np.argmax(probs * weights, axis=1)
    score = f1_score(y_true, preds, average="macro", zero_division=0)
    return score, preds


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(ROOT_DIR, "data"))
    parser.add_argument("--weights-path", default=os.path.join(ROOT_DIR, "submission", "model", "post_weights.json"))
    parser.add_argument("--max-samples", type=int, default=12000)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--word-features", type=int, default=2500)
    parser.add_argument("--char-features", type=int, default=1500)
    parser.add_argument("--n-estimators", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--num-leaves", type=int, default=31)
    parser.add_argument("--maxiter", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    exp11 = load_exp11()

    rows = exp11.load_data(args.data_dir)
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
        print(f"[exp-13] stratified subset enabled: max_samples={args.max_samples:,}")

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    train_idx, val_idx = list(skf.split(np.zeros(len(rows)), y_all))[args.fold]
    train_rows = [rows[i] for i in train_idx]
    val_rows = [rows[i] for i in val_idx]

    train_texts, train_meta, y_train = exp11.rows_to_features(train_rows, classes)
    val_texts, val_meta, y_val = exp11.rows_to_features(val_rows, classes)
    X_train, X_val = exp11.vectorize_train_val(
        train_texts,
        val_texts,
        train_meta,
        val_meta,
        args.word_features,
        args.char_features,
    )

    print(
        f"[exp-13] rows={len(rows):,}, train={len(train_rows):,}, val={len(val_rows):,}, "
        f"features={args.word_features}+{args.char_features}, n_estimators={args.n_estimators}"
    )

    clf = lgb.LGBMClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_bin=127,
        colsample_bytree=0.5,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=12,
        class_weight="balanced",
        n_jobs=-1,
        random_state=args.seed,
        verbose=-1,
        force_col_wise=True,
    )
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_val)

    raw_score, raw_preds = score_with_weights(probs, y_val, np.ones(len(classes)))
    existing_weights = load_existing_weights(classes, args.weights_path)
    existing_score, _ = score_with_weights(probs, y_val, existing_weights)
    tuned_weights, tuned_score = optimize_multipliers(probs, y_val, args.maxiter)
    tuned_score, tuned_preds = score_with_weights(probs, y_val, tuned_weights)

    print(f"\n[exp-13] raw argmax Macro-F1: {raw_score:.4f}")
    print(f"[exp-13] existing post_weights Macro-F1: {existing_score:.4f} ({existing_score - raw_score:+.4f})")
    print(f"[exp-13] tuned multiplier Macro-F1: {tuned_score:.4f} ({tuned_score - raw_score:+.4f})")

    print("\n[exp-13] tuned class multipliers:")
    for cls, weight in sorted(zip(classes, tuned_weights), key=lambda x: x[1], reverse=True):
        print(f"  {cls:18s} x{weight:.3f}")

    print("\n[exp-13] tuned classification report:")
    print(classification_report(y_val, tuned_preds, target_names=classes, zero_division=0))


if __name__ == "__main__":
    sys.path.append(ROOT_DIR)
    main()
