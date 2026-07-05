"""Class-wise member weights for the deployment blend.

Current recipe: scalar weight per member + class multiplier (rank-1 W).
Hypothesis: a full member x class weight matrix W (score[:,c] = sum_m W[m,c]*P_m[:,c])
lets strong members own the classes they are good at. Class multipliers are absorbed
into W's column scales. Tuned on fold-1, honestly checked on fold-2 with frozen W
(deploy_5 members only, since klue_v4_12ep has no fold-2 run).
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "experiments" / "slm27-common" / "prob_cache"

ALL_ACTIONS = [
    "apply_patch", "ask_user", "edit_file", "glob_pattern", "grep_search",
    "lint_or_typecheck", "list_directory", "plan_task", "read_file",
    "respond_only", "run_bash", "run_tests", "web_search", "write_file",
]


def normalize_rows(mat):
    mat = np.maximum(mat.astype(np.float64), 1e-9)
    return (mat / mat.sum(axis=1, keepdims=True)).astype(np.float32)


def tune_multipliers(scores, y_true, maxiter=140):
    def loss(log_weights):
        preds = np.argmax(scores * np.exp(log_weights), axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    res = minimize(loss, np.zeros(scores.shape[1]), method="Powell", options={"maxiter": maxiter, "disp": False})
    return np.exp(res.x)


def macro_from_W(W, mats, y):
    blend = np.zeros_like(mats[0], dtype=np.float64)
    for m in range(len(mats)):
        blend += mats[m] * W[m][None, :]
    return float(f1_score(y, np.argmax(blend, axis=1), average="macro", zero_division=0))


def load_fold1_scores():
    c1 = np.load(CACHE_DIR / "fold1_scores.npz", allow_pickle=True)
    c2 = np.load(CACHE_DIR / "fold1_scores_v2.npz", allow_pickle=True)
    val_idx = c1["val_idx"]
    y_val = c1["y_val"]
    scores = {}
    for cache in (c1, c2):
        for key in cache.files:
            if key.startswith("score_"):
                scores[key.removeprefix("score_")] = normalize_rows(cache[key])
    for name, folder in [
        ("klue_v4", "slm27-017-klue-rich-v4"),
        ("klue_v4_12ep", "slm27-022-klue-v4-12ep"),
        ("deberta_v4", "slm27-018-deberta-rich-v4"),
    ]:
        tdir = ROOT / "experiments" / folder
        if (tdir / "val_probs.npy").exists() and np.array_equal(np.load(tdir / "val_idx.npy"), val_idx):
            scores[name] = normalize_rows(np.load(tdir / "val_probs.npy"))
    return scores, y_val


def load_fold2_scores():
    c = np.load(CACHE_DIR / "fold2_scores.npz", allow_pickle=True)
    val_idx = c["val_idx"]
    y_val = c["y_val"]
    scores = {}
    for key in c.files:
        if key.startswith("score_"):
            scores[key.removeprefix("score_")] = normalize_rows(c[key])
    for name, folder in [
        ("klue_v4", "slm27-023-klue-v4-fold2"),
        ("deberta_v4", "slm27-025-deberta-v4-fold2"),
    ]:
        tdir = ROOT / "experiments" / folder
        if (tdir / "val_probs.npy").exists() and np.array_equal(np.load(tdir / "val_idx.npy"), val_idx):
            scores[name] = normalize_rows(np.load(tdir / "val_probs.npy"))
    return scores, y_val


def global_baseline(mats, y):
    """Reproduce the scalar-weight + multiplier recipe as the starting point."""
    n = len(mats)
    rng = np.random.default_rng(42)
    best_w = np.ones(n) / n
    stacked = np.stack(mats)

    def macro_of(w):
        blend = np.tensordot(w, stacked, axes=1)
        return float(f1_score(y, np.argmax(blend, axis=1), average="macro", zero_division=0))

    best_m = macro_of(best_w)
    for _ in range(200):
        w = rng.dirichlet(np.ones(n) * 1.2)
        m = macro_of(w)
        if m > best_m:
            best_m, best_w = m, w
    for _ in range(3):
        for i in range(n):
            for delta in (-0.1, -0.05, 0.05, 0.1, 0.2):
                w = best_w.copy()
                w[i] = max(0.0, w[i] + delta)
                if w.sum() <= 0:
                    continue
                m = macro_of(w)
                if m > best_m:
                    best_m, best_w = m, w / w.sum()
    blend = np.tensordot(best_w, stacked, axes=1)
    mult = tune_multipliers(blend, y)
    tuned = float(f1_score(y, np.argmax(blend * mult, axis=1), average="macro", zero_division=0))
    return best_w, mult, best_m, tuned


def classwise_refine(mats, y, W_init, passes=4, factors=(0.5, 0.7, 0.85, 1.18, 1.4, 2.0)):
    W = W_init.copy()
    best = macro_from_W(W, mats, y)
    n_members, n_classes = W.shape
    for p in range(passes):
        improved = False
        for c in range(n_classes):
            for m in range(n_members):
                base = W[m, c]
                for f in factors:
                    W[m, c] = base * f
                    score = macro_from_W(W, mats, y)
                    if score > best + 1e-6:
                        best = score
                        base = W[m, c]
                        improved = True
                    else:
                        W[m, c] = base
        print(f"[slm27-042] pass {p+1}: fold1 macro={best:.4f}", flush=True)
        if not improved:
            break
    return W, best


def main():
    start = time.time()
    f1_scores, y1 = load_fold1_scores()
    f2_scores, y2 = load_fold2_scores()

    members5 = ["klue_v4", "deberta_v4", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"]
    members6 = members5 + ["klue_v4_12ep"]

    result = {"experiment_id": "slm27-042", "variants": {}}

    for tag, members in [("deploy_5", members5), ("deploy_6", members6)]:
        mats1 = [f1_scores[m].astype(np.float64) for m in members]
        w, mult, raw, tuned = global_baseline(mats1, y1)
        W_init = np.outer(w, mult)
        W, best1 = classwise_refine(mats1, y1, W_init)
        entry = {
            "members": members,
            "fold1_global_tuned": tuned,
            "fold1_classwise": best1,
            "W": {m: [float(x) for x in W[i]] for i, m in enumerate(members)},
        }
        if all(m in f2_scores for m in members):
            mats2 = [f2_scores[m].astype(np.float64) for m in members]
            frozen_global = macro_from_W(np.outer(w, mult), mats2, y2)
            frozen_classwise = macro_from_W(W, mats2, y2)
            entry["fold2_frozen_global"] = frozen_global
            entry["fold2_frozen_classwise"] = frozen_classwise
            print(f"[slm27-042] {tag} fold2 frozen: global={frozen_global:.4f} classwise={frozen_classwise:.4f}", flush=True)
        result["variants"][tag] = entry
        print(f"[slm27-042] {tag}: fold1 global={tuned:.4f} classwise={best1:.4f}", flush=True)

    result["elapsed_sec"] = round(time.time() - start, 2)
    with (OUT_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "W"} for k, v in result["variants"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
