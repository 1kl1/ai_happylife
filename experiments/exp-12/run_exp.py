"""[exp-12] Fast probability multiplier tuning on minority classes.

This experiment reuses exp-11 feature extraction and checks whether class-wise
probability multipliers can improve a quick validation split. It is a local
diagnostic for the next submission-oriented post-processing pass.
"""

import argparse
import importlib.util
import os
import sys

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split


ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
EXP11_PATH = os.path.join(ROOT_DIR, "experiments", "exp-11", "run_exp.py")


def load_exp11():
    spec = importlib.util.spec_from_file_location("exp11_run_exp", EXP11_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def optimize_multipliers(probs, y_true, maxiter):
    def loss(weights):
        preds = np.argmax(probs * weights, axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    init = np.ones(probs.shape[1], dtype=np.float64)
    res = minimize(loss, init, method="Powell", options={"maxiter": maxiter, "disp": False})
    weights = np.maximum(res.x, 0.05)
    weights = weights / np.mean(weights)
    return weights, -float(res.fun)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(ROOT_DIR, "data"))
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--word-features", type=int, default=6000)
    parser.add_argument("--char-features", type=int, default=4000)
    parser.add_argument("--sgd-alpha", type=float, default=1e-5)
    parser.add_argument("--maxiter", type=int, default=80)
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
        print(f"[exp-12] stratified subset enabled: max_samples={args.max_samples:,}")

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
        f"[exp-12] rows={len(rows):,}, train={len(train_rows):,}, val={len(val_rows):,}, "
        f"features={args.word_features}+{args.char_features}"
    )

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
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_val)

    base_preds = np.argmax(probs, axis=1)
    base_score = f1_score(y_val, base_preds, average="macro", zero_division=0)
    weights, tuned_score = optimize_multipliers(probs, y_val, args.maxiter)
    tuned_preds = np.argmax(probs * weights, axis=1)

    print(f"\n[exp-12] baseline argmax Macro-F1: {base_score:.4f}")
    print(f"[exp-12] tuned multiplier Macro-F1: {tuned_score:.4f}")
    print(f"[exp-12] delta: {tuned_score - base_score:+.4f}")

    print("\n[exp-12] learned class multipliers:")
    for cls, weight in sorted(zip(classes, weights), key=lambda x: x[1], reverse=True):
        print(f"  {cls:18s} x{weight:.3f}")

    print("\n[exp-12] tuned classification report:")
    print(classification_report(y_val, tuned_preds, target_names=classes, zero_division=0))


if __name__ == "__main__":
    sys.path.append(ROOT_DIR)
    main()
