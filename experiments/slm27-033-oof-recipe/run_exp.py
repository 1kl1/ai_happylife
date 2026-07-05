"""Tune the final deployment recipe on true 5-fold OOF probabilities (70k rows).

Protocol: tune weights+multipliers on folds 2-5 OOF (56k), report honest score on fold-1 (14k),
then also report the full-OOF-tuned numbers for the deployment recipe.
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import classification_report, f1_score


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
CACHE_DIR = ROOT / "experiments" / "slm27-common" / "prob_cache"

ALL_ACTIONS = [
    "apply_patch", "ask_user", "edit_file", "glob_pattern", "grep_search",
    "lint_or_typecheck", "list_directory", "plan_task", "read_file",
    "respond_only", "run_bash", "run_tests", "web_search", "write_file",
]
MEMBERS = ["klue_v4", "deberta_v4", "xgb_gpu", "ridge_lean", "ridge_lean_v2", "linear_svc_full_v2"]
FOLD_TRANSFORMER_DIRS = {
    0: {"klue_v4": "slm27-017-klue-rich-v4", "deberta_v4": "slm27-018-deberta-rich-v4"},
    1: {"klue_v4": "slm27-023-klue-v4-fold2", "deberta_v4": "slm27-025-deberta-v4-fold2"},
}


def normalize_rows(mat):
    mat = np.maximum(mat.astype(np.float64), 1e-9)
    return (mat / mat.sum(axis=1, keepdims=True)).astype(np.float32)


def tune_multipliers(scores, y_true, maxiter=140):
    def loss(log_weights):
        preds = np.argmax(scores * np.exp(log_weights), axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    res = minimize(loss, np.zeros(scores.shape[1]), method="Powell", options={"maxiter": maxiter, "disp": False})
    return np.exp(res.x)


def main():
    start = time.time()
    n_total = 70000
    oof = {m: np.zeros((n_total, len(ALL_ACTIONS)), dtype=np.float32) for m in MEMBERS}
    y_all = np.full(n_total, -1, dtype=np.int64)
    fold_of = np.full(n_total, -1, dtype=np.int64)

    for fold in range(5):
        path = CACHE_DIR / f"fold{fold + 1}_scores.npz"
        if not path.exists():
            raise SystemExit(f"missing {path}")
        cache = np.load(path, allow_pickle=True)
        val_idx = cache["val_idx"]
        y_all[val_idx] = cache["y_val"]
        fold_of[val_idx] = fold
        scores = {
            key.removeprefix("score_"): normalize_rows(cache[key])
            for key in cache.files
            if key.startswith("score_")
        }
        if fold == 0:
            v2_path = CACHE_DIR / "fold1_scores_v2.npz"
            if v2_path.exists():
                v2_cache = np.load(v2_path, allow_pickle=True)
                if np.array_equal(v2_cache["val_idx"], val_idx):
                    for key in v2_cache.files:
                        if key.startswith("score_"):
                            scores[key.removeprefix("score_")] = normalize_rows(v2_cache[key])
        for name, folder in FOLD_TRANSFORMER_DIRS.get(fold, {}).items():
            tdir = ROOT / "experiments" / folder
            if (tdir / "val_probs.npy").exists() and np.array_equal(np.load(tdir / "val_idx.npy"), val_idx):
                scores[name] = normalize_rows(np.load(tdir / "val_probs.npy"))
        for m in MEMBERS:
            if m not in scores:
                print(f"[oof-recipe] fold{fold + 1} missing {m}; leaving zeros", flush=True)
                continue
            oof[m][val_idx] = scores[m]

    assert (y_all >= 0).all(), "not all rows covered by OOF folds"
    members = [m for m in MEMBERS if oof[m].sum() > 0]
    print(f"[oof-recipe] members: {members}", flush=True)

    tune_mask = fold_of != 0
    eval_mask = fold_of == 0
    y_tune, y_eval = y_all[tune_mask], y_all[eval_mask]
    mats_tune = [oof[m][tune_mask] for m in members]
    mats_eval = [oof[m][eval_mask] for m in members]

    def blend_of(mats, w):
        w = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
        w = w / max(w.sum(), 1e-12)
        return sum(float(wi) * mat for wi, mat in zip(w, mats))

    rng = np.random.default_rng(42)
    best_w = np.ones(len(members)) / len(members)
    best_m = f1_score(y_tune, np.argmax(blend_of(mats_tune, best_w), axis=1), average="macro", zero_division=0)
    for _ in range(250):
        w = rng.dirichlet(np.ones(len(members)) * 1.2)
        m = f1_score(y_tune, np.argmax(blend_of(mats_tune, w), axis=1), average="macro", zero_division=0)
        if m > best_m:
            best_m, best_w = m, w
    for _ in range(3):
        for i in range(len(members)):
            for delta in (-0.08, -0.04, 0.04, 0.08, 0.16):
                w = best_w.copy()
                w[i] = max(0.0, w[i] + delta)
                if w.sum() <= 0:
                    continue
                m = f1_score(y_tune, np.argmax(blend_of(mats_tune, w), axis=1), average="macro", zero_division=0)
                if m > best_m:
                    best_m, best_w = m, w / w.sum()

    blend_tune = blend_of(mats_tune, best_w)
    mult = tune_multipliers(blend_tune, y_tune)
    tune_macro = float(f1_score(y_tune, np.argmax(blend_tune * mult, axis=1), average="macro", zero_division=0))

    blend_eval = blend_of(mats_eval, best_w)
    eval_raw = float(f1_score(y_eval, np.argmax(blend_eval, axis=1), average="macro", zero_division=0))
    eval_final = float(f1_score(y_eval, np.argmax(blend_eval * mult, axis=1), average="macro", zero_division=0))
    print(f"[oof-recipe] tuned-on-2345: tune={tune_macro:.4f} | fold1 honest raw={eval_raw:.4f} final={eval_final:.4f}", flush=True)

    # Full-OOF recipe for deployment (uses all 70k for the final numbers).
    mats_all = [oof[m] for m in members]
    blend_all = blend_of(mats_all, best_w)
    mult_all = tune_multipliers(blend_all, y_all)
    full_macro = float(f1_score(y_all, np.argmax(blend_all * mult_all, axis=1), average="macro", zero_division=0))
    per_fold = {}
    for fold in range(5):
        mask = fold_of == fold
        per_fold[f"fold{fold + 1}"] = float(
            f1_score(y_all[mask], np.argmax((blend_all * mult_all)[mask], axis=1), average="macro", zero_division=0)
        )
    print(f"[oof-recipe] full-OOF macro={full_macro:.4f} per-fold={per_fold}", flush=True)

    report = classification_report(
        y_all, np.argmax(blend_all * mult_all, axis=1), labels=list(range(len(ALL_ACTIONS))),
        target_names=ALL_ACTIONS, output_dict=True, zero_division=0,
    )
    result = {
        "experiment_id": "slm27-033",
        "description": "Final recipe tuned on 5-fold OOF; honest fold-1 check with fold-2345 tuning.",
        "members": members,
        "honest": {"tuned_on_folds2345": tune_macro, "fold1_raw": eval_raw, "fold1_final": eval_final},
        "full_oof": {
            "macro_f1": full_macro,
            "per_fold": per_fold,
            "weights": {m: float(w) for m, w in zip(members, best_w)},
            "multipliers": {ALL_ACTIONS[i]: float(mult_all[i]) for i in range(len(ALL_ACTIONS))},
        },
        "per_class_f1_oof": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"honest": result["honest"], "full_oof_macro": full_macro}, indent=2), flush=True)


if __name__ == "__main__":
    main()
