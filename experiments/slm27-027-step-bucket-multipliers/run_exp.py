import importlib.util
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
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

ALL_ACTIONS = base.ALL_ACTIONS

FOLD1_TRANSFORMERS = {
    "klue_v4": "slm27-017-klue-rich-v4",
    "klue_v4_12ep": "slm27-022-klue-v4-12ep",
    "deberta_v4": "slm27-018-deberta-rich-v4",
}
FOLD2_TRANSFORMERS = {
    "klue_v4": "slm27-023-klue-v4-fold2",
    "deberta_v4": "slm27-025-deberta-v4-fold2",
}


def normalize_rows(mat):
    mat = np.maximum(mat.astype(np.float64), 1e-9)
    return (mat / mat.sum(axis=1, keepdims=True)).astype(np.float32)


def tune_multipliers(scores, y_true, maxiter=120):
    def loss(log_weights):
        preds = np.argmax(scores * np.exp(log_weights), axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    res = minimize(loss, np.zeros(scores.shape[1]), method="Powell", options={"maxiter": maxiter, "disp": False})
    return np.exp(res.x)


def bucket_of(step):
    if step <= 0:
        return "s0"
    if step <= 2:
        return "s1_2"
    if step <= 5:
        return "s3_5"
    if step <= 9:
        return "s6_9"
    return "s10p"


def load_members(cache_path, transformer_map, val_idx_expected=None):
    cache = np.load(cache_path, allow_pickle=True)
    val_idx = cache["val_idx"]
    if val_idx_expected is not None:
        assert np.array_equal(val_idx, val_idx_expected)
    scores = {
        key.removeprefix("score_"): normalize_rows(cache[key])
        for key in cache.files
        if key.startswith("score_")
    }
    for name, folder in transformer_map.items():
        tdir = ROOT / "experiments" / folder
        if (tdir / "val_probs.npy").exists() and np.array_equal(np.load(tdir / "val_idx.npy"), val_idx):
            scores[name] = normalize_rows(np.load(tdir / "val_probs.npy"))
    return cache, val_idx, scores


def blend_scores(scores, weights):
    active = {n: w for n, w in weights.items() if n in scores and w > 0}
    wsum = sum(active.values())
    return sum((w / wsum) * scores[n] for n, w in active.items()), sorted(active)


def main():
    start = time.time()
    ids, samples, labels = base.load_data()
    steps = np.asarray([base.parse_step(sid) for sid in ids])

    pruned = json.loads(PRUNED_METRICS.read_text(encoding="utf-8"))
    w6 = pruned["subsets"]["deploy_6"]["weights"]
    global_mult6 = np.asarray([pruned["subsets"]["deploy_6"]["multipliers"][a] for a in ALL_ACTIONS], dtype=np.float32)
    w5 = pruned["subsets"]["deploy_5"]["weights"]
    global_mult5 = np.asarray([pruned["subsets"]["deploy_5"]["multipliers"][a] for a in ALL_ACTIONS], dtype=np.float32)

    c1a = CACHE_DIR / "fold1_scores.npz"
    c1b = CACHE_DIR / "fold1_scores_v2.npz"
    cache1, val1, scores1 = load_members(c1a, FOLD1_TRANSFORMERS)
    _, _, scores1b = load_members(c1b, {}, val_idx_expected=val1)
    scores1.update(scores1b)
    y1 = cache1["y_val"]
    cache2, val2, scores2 = load_members(CACHE_DIR / "fold2_scores.npz", FOLD2_TRANSFORMERS)
    y2 = cache2["y_val"]

    blend1, used1 = blend_scores(scores1, w6)
    blend2, used2 = blend_scores(scores2, w5)
    buckets1 = np.asarray([bucket_of(s) for s in steps[val1]])
    buckets2 = np.asarray([bucket_of(s) for s in steps[val2]])

    result = {
        "experiment_id": "slm27-027",
        "description": "Per-step-bucket class multipliers learned on fold-1, honestly validated on fold-2.",
        "fold1_members": used1,
        "fold2_members": used2,
    }

    base1 = float(f1_score(y1, np.argmax(blend1 * global_mult6, axis=1), average="macro", zero_division=0))
    base2 = float(f1_score(y2, np.argmax(blend2 * global_mult5, axis=1), average="macro", zero_division=0))
    print(f"[slm27-027] baseline global-mult fold1={base1:.4f} fold2={base2:.4f}", flush=True)

    # Learn per-bucket multipliers on fold-1 (starting from the global vector).
    bucket_mults = {}
    for bucket in ("s0", "s1_2", "s3_5", "s6_9", "s10p"):
        rows = np.where(buckets1 == bucket)[0]
        if len(rows) < 400:
            bucket_mults[bucket] = global_mult6
            continue
        sub_scores = blend1[rows] * global_mult6
        resid = tune_multipliers(sub_scores, y1[rows], maxiter=70)
        # Shrink the residual toward 1 to reduce per-bucket overfitting.
        resid = np.power(resid, 0.6)
        bucket_mults[bucket] = global_mult6 * resid
        print(f"[slm27-027] bucket {bucket}: rows={len(rows)}", flush=True)

    def apply_bucket_mult(blend, buckets, mult_map, fallback):
        out = np.empty_like(blend)
        for bucket in np.unique(buckets):
            rows = np.where(buckets == bucket)[0]
            out[rows] = blend[rows] * mult_map.get(bucket, fallback)
        return out

    tuned1 = float(
        f1_score(y1, np.argmax(apply_bucket_mult(blend1, buckets1, bucket_mults, global_mult6), axis=1),
                 average="macro", zero_division=0)
    )
    # Honest transfer: fold-2 uses deploy_5 blend but the same bucket residuals re-based on mult5.
    bucket_mults2 = {
        b: global_mult5 * (bucket_mults[b] / np.maximum(global_mult6, 1e-9))
        for b in bucket_mults
    }
    tuned2 = float(
        f1_score(y2, np.argmax(apply_bucket_mult(blend2, buckets2, bucket_mults2, global_mult5), axis=1),
                 average="macro", zero_division=0)
    )
    print(f"[slm27-027] bucket-mult fold1={tuned1:.4f} fold2={tuned2:.4f}", flush=True)

    result["baseline"] = {"fold1": base1, "fold2": base2}
    result["bucket_mult"] = {"fold1": tuned1, "fold2": tuned2}
    result["verdict"] = "adopt" if (tuned2 > base2 + 0.001 and tuned1 > base1) else "reject"
    result["bucket_multipliers"] = {b: {a: float(m[i]) for i, a in enumerate(ALL_ACTIONS)} for b, m in bucket_mults.items()}
    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"baseline": result["baseline"], "bucket_mult": result["bucket_mult"], "verdict": result["verdict"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
