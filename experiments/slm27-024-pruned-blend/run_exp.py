import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import f1_score


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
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
        weights = np.exp(log_weights)
        preds = np.argmax(scores * weights, axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    res = minimize(loss, np.zeros(scores.shape[1]), method="Powell", options={"maxiter": maxiter, "disp": False})
    weights = np.exp(res.x)
    return weights / weights.mean()


def search_blend(scores, names, y_val, rng, n_random=200):
    mats = [scores[n] for n in names]

    def blend_of(w):
        w = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
        w = w / max(w.sum(), 1e-12)
        return sum(float(wi) * m for wi, m in zip(w, mats))

    def macro_of(w):
        return float(f1_score(y_val, np.argmax(blend_of(w), axis=1), average="macro", zero_division=0))

    best_w = np.ones(len(names)) / len(names)
    best_m = macro_of(best_w)
    for _ in range(n_random):
        w = rng.dirichlet(np.ones(len(names)) * 1.2)
        m = macro_of(w)
        if m > best_m:
            best_m, best_w = m, w
    for _ in range(3):
        for i in range(len(names)):
            for delta in (-0.1, -0.05, 0.05, 0.1, 0.2):
                w = best_w.copy()
                w[i] = max(0.0, w[i] + delta)
                if w.sum() <= 0:
                    continue
                m = macro_of(w)
                if m > best_m:
                    best_m, best_w = m, w / w.sum()
    blend = blend_of(best_w)
    mult = tune_multipliers(blend, y_val)
    tuned = float(f1_score(y_val, np.argmax(blend * mult, axis=1), average="macro", zero_division=0))
    return best_w, best_m, mult, tuned


def main():
    start = time.time()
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
        ("e5_v4", "slm27-021-e5-rich-v4"),
        ("klue_large", "slm27-028-klue-large-v4"),
        ("qwen05_v4", "slm27-029-qwen05-v4-seqcls"),
    ]:
        tdir = ROOT / "experiments" / folder
        if (tdir / "val_probs.npy").exists():
            if np.array_equal(np.load(tdir / "val_idx.npy"), val_idx):
                scores[name] = normalize_rows(np.load(tdir / "val_probs.npy"))

    subsets = {
        "deploy_5": ["klue_v4", "deberta_v4", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"],
        "deploy_6": ["klue_v4", "klue_v4_12ep", "deberta_v4", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"],
        "deploy_7": ["klue_v4", "klue_v4_12ep", "deberta_v4", "xgb_gpu", "ridge_lean", "ridge_lean_v2", "linear_svc_full_v2"],
        "transformers_only": ["klue_v4", "klue_v4_12ep", "deberta_v4"],
        "klue_xgb_ridge": ["klue_v4", "xgb_gpu", "ridge_lean_v2"],
    }
    if "e5_v4" in scores:
        subsets["deploy_6_e5"] = ["klue_v4", "deberta_v4", "e5_v4", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"]
    if "klue_large" in scores:
        subsets["large_only"] = ["klue_large"]
        subsets["large_plus_classical"] = ["klue_large", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"]
        subsets["large_plus_base"] = ["klue_large", "klue_v4", "deberta_v4", "xgb_gpu", "ridge_lean_v2"]
        subsets["deploy_8_large"] = ["klue_large", "klue_v4", "klue_v4_12ep", "deberta_v4", "xgb_gpu", "ridge_lean", "ridge_lean_v2", "linear_svc_full_v2"]
    if "qwen05_v4" in scores:
        subsets["qwen_plus_best"] = ["qwen05_v4", "klue_v4", "deberta_v4", "xgb_gpu", "ridge_lean_v2"]
        if "klue_large" in scores:
            subsets["all_big"] = ["klue_large", "qwen05_v4", "klue_v4", "klue_v4_12ep", "deberta_v4", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"]

    rng = np.random.default_rng(42)
    result = {"experiment_id": "slm27-024", "description": "Pruned deployment blends over cached fold-1 probs.", "subsets": {}}
    best = {"macro_f1": -1.0}
    for tag, names in subsets.items():
        missing = [n for n in names if n not in scores]
        if missing:
            print(f"[slm27-024] skip {tag} (missing {missing})", flush=True)
            continue
        w, raw, mult, tuned = search_blend(scores, names, y_val, rng)
        result["subsets"][tag] = {
            "members": names,
            "raw_macro_f1": raw,
            "tuned_macro_f1": tuned,
            "weights": {n: float(x) for n, x in zip(names, w)},
            "multipliers": {ALL_ACTIONS[i]: float(mult[i]) for i in range(len(ALL_ACTIONS))},
        }
        print(f"[slm27-024] {tag}: raw={raw:.4f} tuned={tuned:.4f}", flush=True)
        if tuned > best["macro_f1"]:
            best = {"macro_f1": tuned, "mode": tag}

    result["best"] = best
    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best, "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
