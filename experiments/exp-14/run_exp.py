"""[exp-14] OOF probability cache and multiplier tuning pipeline.

Purpose:
    Move exp-13's LightGBM multiplier signal closer to the final submission
    workflow by caching validation probabilities per fold, then tuning class
    multipliers on the combined OOF slice.

This script is resumable:
    - Each fold writes artifacts/fold_{k}_probs.npz
    - Re-run with --skip-existing to avoid retraining completed folds
    - Use --folds 0,1,2 for partial OOF checks before running all folds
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
DEFAULT_ARTIFACT_DIR = os.path.join(ROOT_DIR, "experiments", "exp-14", "artifacts")


def load_exp11():
    spec = importlib.util.spec_from_file_location("exp11_run_exp", EXP11_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_fold_list(folds_arg, n_splits):
    if folds_arg.lower() == "all":
        return list(range(n_splits))
    return [int(x.strip()) for x in folds_arg.split(",") if x.strip()]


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


def save_weights_json(classes, weights, path):
    weights_dict = {cls: float(weight) for cls, weight in zip(classes, weights)}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(weights_dict, f, indent=2, ensure_ascii=False)


def load_rows(args, exp11):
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
        print(f"[exp-14] stratified subset enabled: max_samples={args.max_samples:,}")

    return rows, classes, y_all


def train_fold(args, exp11, classes, rows, train_idx, val_idx, fold, out_path):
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

    clf = lgb.LGBMClassifier(
        n_estimators=args.n_estimators,
        learning_rate=args.learning_rate,
        num_leaves=args.num_leaves,
        max_bin=args.max_bin,
        colsample_bytree=args.colsample_bytree,
        subsample=args.subsample,
        subsample_freq=1,
        min_child_samples=args.min_child_samples,
        class_weight="balanced",
        n_jobs=-1,
        random_state=args.seed + fold,
        verbose=-1,
        force_col_wise=True,
    )
    clf.fit(X_train, y_train)
    probs = clf.predict_proba(X_val)
    raw_preds = np.argmax(probs, axis=1)
    raw_score = f1_score(y_val, raw_preds, average="macro", zero_division=0)

    np.savez_compressed(
        out_path,
        fold=np.array([fold], dtype=np.int64),
        val_idx=np.asarray(val_idx, dtype=np.int64),
        y_val=y_val.astype(np.int64),
        probs=probs.astype(np.float32),
        classes=np.asarray(classes),
        raw_score=np.array([raw_score], dtype=np.float32),
    )
    print(f"[exp-14] fold={fold} raw Macro-F1={raw_score:.4f} saved={out_path}")


def load_cached_oof(artifact_dir, folds):
    chunks = []
    for fold in folds:
        path = os.path.join(artifact_dir, f"fold_{fold}_probs.npz")
        if not os.path.exists(path):
            print(f"[exp-14] missing fold cache: {path}")
            continue
        data = np.load(path, allow_pickle=True)
        chunks.append((fold, data["y_val"], data["probs"], data["classes"].tolist()))
    if not chunks:
        raise RuntimeError("No cached fold probability files found.")

    classes = chunks[0][3]
    y = np.concatenate([chunk[1] for chunk in chunks])
    probs = np.vstack([chunk[2] for chunk in chunks])
    return classes, y, probs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=os.path.join(ROOT_DIR, "data"))
    parser.add_argument("--artifact-dir", default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--max-samples", type=int, default=20000)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--folds", default="0", help="'all' or comma-separated fold numbers, e.g. 0,1")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--tune-only", action="store_true")
    parser.add_argument("--word-features", type=int, default=5000)
    parser.add_argument("--char-features", type=int, default=3000)
    parser.add_argument("--n-estimators", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=0.07)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--max-bin", type=int, default=127)
    parser.add_argument("--colsample-bytree", type=float, default=0.5)
    parser.add_argument("--subsample", type=float, default=0.8)
    parser.add_argument("--min-child-samples", type=int, default=12)
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.artifact_dir, exist_ok=True)
    folds = parse_fold_list(args.folds, args.n_splits)
    exp11 = load_exp11()

    if not args.tune_only:
        rows, classes, y_all = load_rows(args, exp11)
        splits = list(StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed).split(np.zeros(len(rows)), y_all))
        print(
            f"[exp-14] rows={len(rows):,}, folds={folds}, features={args.word_features}+{args.char_features}, "
            f"n_estimators={args.n_estimators}"
        )

        for fold in folds:
            out_path = os.path.join(args.artifact_dir, f"fold_{fold}_probs.npz")
            if args.skip_existing and os.path.exists(out_path):
                print(f"[exp-14] fold={fold} cache exists, skipping")
                continue
            train_idx, val_idx = splits[fold]
            train_fold(args, exp11, classes, rows, train_idx, val_idx, fold, out_path)

    classes, y_oof, probs_oof = load_cached_oof(args.artifact_dir, folds)
    raw_preds = np.argmax(probs_oof, axis=1)
    raw_score = f1_score(y_oof, raw_preds, average="macro", zero_division=0)
    weights, tuned_score = optimize_multipliers(probs_oof, y_oof, args.maxiter)
    tuned_preds = np.argmax(probs_oof * weights, axis=1)
    tuned_score = f1_score(y_oof, tuned_preds, average="macro", zero_division=0)

    weights_path = os.path.join(args.artifact_dir, "tuned_post_weights.json")
    save_weights_json(classes, weights, weights_path)

    print(f"\n[exp-14] cached OOF rows={len(y_oof):,}, folds={folds}")
    print(f"[exp-14] raw argmax Macro-F1: {raw_score:.4f}")
    print(f"[exp-14] tuned multiplier Macro-F1: {tuned_score:.4f} ({tuned_score - raw_score:+.4f})")
    print(f"[exp-14] tuned weights saved: {weights_path}")

    print("\n[exp-14] tuned class multipliers:")
    for cls, weight in sorted(zip(classes, weights), key=lambda x: x[1], reverse=True):
        print(f"  {cls:18s} x{weight:.3f}")

    print("\n[exp-14] tuned classification report:")
    print(classification_report(y_oof, tuned_preds, target_names=classes, zero_division=0))


if __name__ == "__main__":
    sys.path.append(ROOT_DIR)
    main()
