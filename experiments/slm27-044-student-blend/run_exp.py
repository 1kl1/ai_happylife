"""Add the distilled klue-base student (slm27-032) as an ensemble member on fold-1.

Student trained on folds 2-5 only, so fold-1 blending is honest.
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


def search_blend(mats, y_val, rng, n_random=250):
    def blend_of(w):
        w = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
        w = w / max(w.sum(), 1e-12)
        return sum(float(wi) * m for wi, m in zip(w, mats))

    def macro_of(w):
        return float(f1_score(y_val, np.argmax(blend_of(w), axis=1), average="macro", zero_division=0))

    best_w = np.ones(len(mats)) / len(mats)
    best_m = macro_of(best_w)
    for _ in range(n_random):
        w = rng.dirichlet(np.ones(len(mats)) * 1.2)
        m = macro_of(w)
        if m > best_m:
            best_m, best_w = m, w
    for _ in range(3):
        for i in range(len(mats)):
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
        ("student_base", "slm27-032-ensemble-distill"),
        ("student_large", "slm27-043-distill-large"),
        ("student_12ep", "slm27-045-distill-12ep"),
        ("student_baked", "slm27-047-distill-multbaked"),
        ("student_large_s7", "slm27-046-distill-large-s7"),
        ("student_l448", "slm27-048-distill-large-len448"),
        ("student_l448_s7", "slm27-050-distill-l448-s7"),
        ("gen2", "slm27-052-round2-distill"),
        ("gen2_s7", "slm27-053-round2-s7"),
        ("koelectra", "slm27-055-koelectra-distill"),
        ("krelectra", "slm27-056-krelectra-distill"),
        ("lfm", "slm27-060-lfm25-3ep"),
        ("lfm5", "slm27-061-lfm25-5ep"),
        ("lfm_full", "slm27-062-lfm25-fullft"),
    ]:
        tdir = ROOT / "experiments" / folder
        if (tdir / "val_probs.npy").exists() and np.array_equal(np.load(tdir / "val_idx.npy"), val_idx):
            scores[name] = normalize_rows(np.load(tdir / "val_probs.npy"))

    subsets = {
        "student_only": ["student_base"],
        "deploy_6": ["klue_v4", "klue_v4_12ep", "deberta_v4", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"],
        "deploy_6_student": ["klue_v4", "klue_v4_12ep", "deberta_v4", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2", "student_base"],
        "student_classical": ["student_base", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"],
        "student_transformers": ["student_base", "klue_v4", "klue_v4_12ep", "deberta_v4"],
    }
    if "student_large" in scores:
        subsets["deploy_6_both_students"] = subsets["deploy_6_student"] + ["student_large"]
        subsets["student_large_only"] = ["student_large"]
        subsets["both_students"] = ["student_base", "student_large"]
        subsets["large_student_classical"] = ["student_large", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"]
        subsets["large_student_klue"] = ["student_large", "klue_v4", "klue_v4_12ep", "deberta_v4"]
        subsets["both_students_xgb"] = ["student_base", "student_large", "xgb_gpu"]
    if "student_12ep" in scores:
        subsets["s12_only"] = ["student_12ep"]
        subsets["s12_large"] = ["student_12ep", "student_large"]
        subsets["s12_base_large"] = ["student_12ep", "student_base", "student_large"]
        subsets["s12_large_xgb"] = ["student_12ep", "student_large", "xgb_gpu"]
    if "student_baked" in scores:
        subsets["baked_only"] = ["student_baked"]
        subsets["baked_large"] = ["student_baked", "student_large"]
        subsets["s12_baked_large"] = ["student_12ep", "student_baked", "student_large"]
    if "student_large_s7" in scores:
        subsets["twin_larges"] = ["student_large", "student_large_s7"]
        subsets["twin_larges_s12"] = ["student_large", "student_large_s7", "student_12ep"]
        subsets["twin_larges_s12_xgb"] = ["student_large", "student_large_s7", "student_12ep", "xgb_gpu"]
        subsets["large_s7_only"] = ["student_large_s7"]
    if "student_l448" in scores:
        subsets["l448_only"] = ["student_l448"]
        subsets["l448_twins288"] = ["student_l448", "student_large", "student_large_s7"]
        subsets["l448_twins288_s12"] = ["student_l448", "student_large", "student_large_s7", "student_12ep"]
        subsets["l448_twins288_s12_xgb"] = ["student_l448", "student_large", "student_large_s7", "student_12ep", "xgb_gpu"]
        subsets["budget_l448_s12_xgb"] = ["student_l448", "student_12ep", "xgb_gpu"]
        subsets["budget_l448_s12"] = ["student_l448", "student_12ep"]
    if "student_l448_s7" in scores:
        subsets["l448_pair"] = ["student_l448", "student_l448_s7"]
        subsets["l448_pair_288pair"] = ["student_l448", "student_l448_s7", "student_large", "student_large_s7"]
        subsets["all_students_xgb"] = ["student_l448", "student_l448_s7", "student_large", "student_large_s7", "student_12ep", "xgb_gpu"]
    if "gen2" in scores:
        subsets["gen2_only"] = ["gen2"]
        subsets["gen2_gen1pair"] = ["gen2", "student_l448", "student_l448_s7"]
        subsets["budget_gen2_s12_xgb"] = ["gen2", "student_12ep", "xgb_gpu"]
        subsets["budget_gen2_s12"] = ["gen2", "student_12ep"]
    if "gen2_s7" in scores:
        subsets["gen2_pair"] = ["gen2", "gen2_s7"]
        subsets["gen2_pair_gen1pair"] = ["gen2", "gen2_s7", "student_l448", "student_l448_s7"]
        subsets["gen2_pair_s12_xgb"] = ["gen2", "gen2_s7", "student_12ep", "xgb_gpu"]
    if "koelectra" in scores:
        subsets["budget_plus_koelectra"] = ["gen2", "student_12ep", "xgb_gpu", "koelectra"]
        subsets["budget_koelectra_swap"] = ["gen2", "koelectra", "xgb_gpu"]
    if "krelectra" in scores:
        subsets["budget_plus_krelectra"] = ["gen2", "student_12ep", "xgb_gpu", "krelectra"]
        subsets["budget_plus_both_electra"] = ["gen2", "student_12ep", "xgb_gpu", "koelectra", "krelectra"]
    if "lfm" in scores:
        subsets["lfm_only"] = ["lfm"]
        subsets["gen2_lfm"] = ["gen2", "lfm"]
        subsets["budget_plus_lfm"] = ["gen2", "student_12ep", "xgb_gpu", "lfm"]
        subsets["gen2pair_lfm_xgb"] = ["gen2", "gen2_s7", "lfm", "xgb_gpu"]
        subsets["lfm_s12_xgb"] = ["lfm", "student_12ep", "xgb_gpu"]
    if "lfm5" in scores:
        subsets["gen2_lfm5"] = ["gen2", "lfm5"]
        subsets["gen2_lfm_lfm5"] = ["gen2", "lfm", "lfm5"]
        subsets["gen2pair_lfm_lfm5_xgb"] = ["gen2", "gen2_s7", "lfm", "lfm5", "xgb_gpu"]
    if "lfm_full" in scores:
        subsets["gen2_lfmfull"] = ["gen2", "lfm_full"]
        subsets["gen2_lfmfull_lfm"] = ["gen2", "lfm_full", "lfm"]
        subsets["gen2pair_lfmfull_xgb"] = ["gen2", "gen2_s7", "lfm_full", "xgb_gpu"]

    rng = np.random.default_rng(42)
    result = {"experiment_id": "slm27-044", "subsets": {}}
    for tag, names in subsets.items():
        missing = [n for n in names if n not in scores]
        if missing:
            print(f"[slm27-044] skip {tag} (missing {missing})", flush=True)
            continue
        mats = [scores[n].astype(np.float64) for n in names]
        w, raw, mult, tuned = search_blend(mats, y_val, rng)
        result["subsets"][tag] = {
            "members": names,
            "raw_macro_f1": raw,
            "tuned_macro_f1": tuned,
            "weights": {n: float(x) for n, x in zip(names, w)},
        }
        print(f"[slm27-044] {tag}: raw={raw:.4f} tuned={tuned:.4f}", flush=True)

    result["elapsed_sec"] = round(time.time() - start, 2)
    with (OUT_DIR / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
