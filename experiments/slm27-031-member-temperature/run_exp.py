"""Per-member temperature calibration before blending: search temps on fold-1, validate frozen on fold-2."""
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
PRUNED_METRICS = ROOT / "experiments" / "slm27-024-pruned-blend" / "metrics.json"

ALL_ACTIONS = [
    "apply_patch", "ask_user", "edit_file", "glob_pattern", "grep_search",
    "lint_or_typecheck", "list_directory", "plan_task", "read_file",
    "respond_only", "run_bash", "run_tests", "web_search", "write_file",
]
FOLD1_TRANSFORMERS = {
    "klue_v4": "slm27-017-klue-rich-v4",
    "deberta_v4": "slm27-018-deberta-rich-v4",
}
FOLD2_TRANSFORMERS = {
    "klue_v4": "slm27-023-klue-v4-fold2",
    "deberta_v4": "slm27-025-deberta-v4-fold2",
}
MEMBERS = ["klue_v4", "deberta_v4", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"]


def normalize_rows(mat):
    mat = np.maximum(mat.astype(np.float64), 1e-9)
    return mat / mat.sum(axis=1, keepdims=True)


def temp_scale(probs, temp):
    scaled = np.power(probs, 1.0 / temp)
    return scaled / scaled.sum(axis=1, keepdims=True)


def tune_multipliers(scores, y_true, maxiter=120):
    def loss(log_weights):
        preds = np.argmax(scores * np.exp(log_weights), axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    res = minimize(loss, np.zeros(scores.shape[1]), method="Powell", options={"maxiter": maxiter, "disp": False})
    return np.exp(res.x)


def load_fold(cache_name, transformer_map):
    cache = np.load(CACHE_DIR / cache_name, allow_pickle=True)
    val_idx = cache["val_idx"]
    scores = {
        key.removeprefix("score_"): normalize_rows(cache[key])
        for key in cache.files
        if key.startswith("score_")
    }
    for name, folder in transformer_map.items():
        tdir = ROOT / "experiments" / folder
        if (tdir / "val_probs.npy").exists() and np.array_equal(np.load(tdir / "val_idx.npy"), val_idx):
            scores[name] = normalize_rows(np.load(tdir / "val_probs.npy"))
    return cache["y_val"], scores


def main():
    start = time.time()
    pruned = json.loads(PRUNED_METRICS.read_text(encoding="utf-8"))
    weights = {m: pruned["subsets"]["deploy_5"]["weights"][m] for m in MEMBERS}
    wsum = sum(weights.values())
    weights = {m: w / wsum for m, w in weights.items()}

    y1, s1 = load_fold("fold1_scores.npz", FOLD1_TRANSFORMERS)
    c1b = np.load(CACHE_DIR / "fold1_scores_v2.npz", allow_pickle=True)
    for key in c1b.files:
        if key.startswith("score_"):
            s1[key.removeprefix("score_")] = normalize_rows(c1b[key])
    y2, s2 = load_fold("fold2_scores.npz", FOLD2_TRANSFORMERS)

    def blend(scores, temps):
        return sum(weights[m] * temp_scale(scores[m], temps[i]) for i, m in enumerate(MEMBERS))

    def macro(y, scores, temps, mult=None):
        b = blend(scores, temps)
        if mult is not None:
            b = b * mult
        return float(f1_score(y, np.argmax(b, axis=1), average="macro", zero_division=0))

    base_temps = np.ones(len(MEMBERS))
    mult_base = tune_multipliers(blend(s1, base_temps), y1)
    base1 = macro(y1, s1, base_temps, mult_base)
    base2 = macro(y2, s2, base_temps, mult_base)
    print(f"[slm27-031] baseline t=1: fold1={base1:.4f} fold2={base2:.4f}", flush=True)

    # Coordinate search over temperatures on fold-1.
    temps = base_temps.copy()
    best1 = base1
    grid = [0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0]
    for _ in range(2):
        for i in range(len(MEMBERS)):
            for t in grid:
                trial = temps.copy()
                trial[i] = t
                m = macro(y1, s1, trial, mult_base)
                if m > best1:
                    best1, temps = m, trial
    mult_t = tune_multipliers(blend(s1, temps), y1)
    tuned1 = macro(y1, s1, temps, mult_t)
    tuned2 = macro(y2, s2, temps, mult_t)
    print(f"[slm27-031] temps={dict(zip(MEMBERS, temps.round(2)))} fold1={tuned1:.4f} fold2={tuned2:.4f}", flush=True)

    result = {
        "experiment_id": "slm27-031",
        "description": "Per-member temperature scaling before blending (search fold-1, frozen fold-2).",
        "baseline": {"fold1": base1, "fold2": base2},
        "temperature": {"fold1": tuned1, "fold2": tuned2, "temps": {m: float(t) for m, t in zip(MEMBERS, temps)}},
        "verdict": "adopt" if tuned2 > base2 + 0.001 else "reject",
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: result[k] for k in ("baseline", "temperature", "verdict")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
