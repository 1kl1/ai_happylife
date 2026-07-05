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
FAMILIES = {
    "modify": ["apply_patch", "edit_file", "write_file"],
    "search": ["glob_pattern", "grep_search", "list_directory", "read_file", "web_search"],
    "execute": ["lint_or_typecheck", "run_bash", "run_tests"],
    "communicate": ["ask_user", "plan_task", "respond_only"],
}


def tune_multipliers(scores, y_true, maxiter=110):
    def loss(log_weights):
        weights = np.exp(log_weights)
        preds = np.argmax(scores * weights, axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    res = minimize(loss, np.zeros(scores.shape[1]), method="Powell", options={"maxiter": maxiter, "disp": False})
    weights = np.exp(res.x)
    return weights / weights.mean()


def normalize_rows(mat):
    mat = np.maximum(mat.astype(np.float64), 1e-9)
    return (mat / mat.sum(axis=1, keepdims=True)).astype(np.float32)


def main():
    start = time.time()
    label_to_id = {label: idx for idx, label in enumerate(ALL_ACTIONS)}

    c1 = np.load(CACHE_DIR / "fold1_scores.npz", allow_pickle=True)
    c2 = np.load(CACHE_DIR / "fold1_scores_v2.npz", allow_pickle=True)
    val_idx = c1["val_idx"]
    assert np.array_equal(val_idx, c2["val_idx"]), "val_idx mismatch between caches"
    y_val = c1["y_val"]

    scores = {}
    for cache, keys in ((c1, [k for k in c1.files if k.startswith("score_")]),
                        (c2, [k for k in c2.files if k.startswith("score_")])):
        for key in keys:
            scores[key.removeprefix("score_")] = normalize_rows(cache[key])

    # Optional transformer probs saved by the GPU runner.
    for name, folder in [
        ("klue_roberta", "slm27-013-klue-roberta"),
        ("deberta_long", "slm27-011-deberta-full-long"),
        ("klue_v4", "slm27-017-klue-rich-v4"),
        ("klue_v4_12ep", "slm27-022-klue-v4-12ep"),
        ("deberta_v4", "slm27-018-deberta-rich-v4"),
        ("e5_v4", "slm27-021-e5-rich-v4"),
        ("lgbm", None),
    ]:
        if folder is None:
            lgbm_path = CACHE_DIR / "fold1_scores_lgbm.npz"
            if lgbm_path.exists():
                lc = np.load(lgbm_path, allow_pickle=True)
                if np.array_equal(lc["val_idx"], val_idx):
                    scores["lgbm"] = normalize_rows(lc["score_lgbm"])
            continue
        tdir = ROOT / "experiments" / folder
        if (tdir / "val_probs.npy").exists():
            tidx = np.load(tdir / "val_idx.npy")
            if np.array_equal(tidx, val_idx):
                scores[name] = normalize_rows(np.load(tdir / "val_probs.npy"))
            else:
                print(f"[slm27-014] {name} val_idx mismatch; skipping", flush=True)

    family_scores = c1["family_scores"]
    family_names = [str(x) for x in c1["family_names"]]
    prior_val = c2["prior_val"] if "prior_val" in c2.files else None

    names = sorted(scores)
    print(f"[slm27-014] members: {names}", flush=True)
    result = {
        "experiment_id": "slm27-014",
        "description": "Grand blend of cached XGB/linear/v2-feature/transformer probabilities with family mask.",
        "members": names,
        "member_macro": {},
    }
    for name in names:
        macro = float(f1_score(y_val, np.argmax(scores[name], axis=1), average="macro", zero_division=0))
        result["member_macro"][name] = macro
        print(f"[slm27-014] {name}: {macro:.4f}", flush=True)

    # --- Weight search: dirichlet exploration + greedy coordinate refinement ---
    rng = np.random.default_rng(42)
    mats = [scores[name] for name in names]

    def blend_of(w):
        w = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
        w = w / max(w.sum(), 1e-12)
        return sum(float(wi) * mat for wi, mat in zip(w, mats))

    def macro_of(w):
        return float(f1_score(y_val, np.argmax(blend_of(w), axis=1), average="macro", zero_division=0))

    best_w = np.ones(len(names)) / len(names)
    best_macro = macro_of(best_w)
    for _ in range(200):
        w = rng.dirichlet(np.ones(len(names)) * 1.2)
        m = macro_of(w)
        if m > best_macro:
            best_macro, best_w = m, w
    for _ in range(3):
        for i in range(len(names)):
            for delta in (-0.1, -0.05, 0.05, 0.1, 0.2):
                w = best_w.copy()
                w[i] = max(0.0, w[i] + delta)
                if w.sum() <= 0:
                    continue
                m = macro_of(w)
                if m > best_macro:
                    best_macro, best_w = m, w / w.sum()
    print(f"[slm27-014] best raw blend={best_macro:.4f}", flush=True)

    blend = blend_of(best_w)
    mult = tune_multipliers(blend, y_val, maxiter=140)
    tuned_macro = float(f1_score(y_val, np.argmax(blend * mult, axis=1), average="macro", zero_division=0))
    print(f"[slm27-014] tuned blend={tuned_macro:.4f}", flush=True)

    result["best_blend"] = {
        "macro_f1": best_macro,
        "tuned_macro_f1": tuned_macro,
        "model_weights": {name: float(w) for name, w in zip(names, best_w)},
        "multipliers": {ALL_ACTIONS[i]: float(mult[i]) for i in range(len(ALL_ACTIONS))},
    }

    # --- Family mask sweep on tuned blend ---
    family_pred = np.argmax(family_scores, axis=1)
    sorted_fam = np.sort(family_scores, axis=1)
    margins = sorted_fam[:, -1] - sorted_fam[:, -2]
    family_to_action_ids = {
        family: np.asarray([label_to_id[a] for a in actions], dtype=np.int64)
        for family, actions in FAMILIES.items()
    }
    blend_tuned = blend * mult
    best = {"macro_f1": tuned_macro, "mode": "no_mask"}
    mask_results = {}

    def apply_mask(mat, threshold, damp=0.05):
        masked = mat.copy()
        rows_on = margins >= threshold
        for family, action_ids in family_to_action_ids.items():
            fam_id = family_names.index(family)
            rows = np.where(rows_on & (family_pred == fam_id))[0]
            if len(rows) == 0:
                continue
            block = np.full(masked.shape[1], damp, dtype=np.float32)
            block[action_ids] = 1.0
            masked[rows] *= block
        return masked

    for threshold in [0.0, 0.06, 0.1, 0.14, 0.2, 0.26]:
        macro = float(f1_score(y_val, np.argmax(apply_mask(blend_tuned, threshold), axis=1), average="macro", zero_division=0))
        mask_results[f"margin_{threshold}"] = macro
        print(f"[slm27-014] mask margin={threshold}: {macro:.4f}", flush=True)
        if macro > best["macro_f1"]:
            best = {"macro_f1": macro, "mode": f"margin_{threshold}"}

    # Mask first, then retune multipliers.
    if best["mode"] != "no_mask":
        threshold = float(best["mode"].split("_")[1])
        masked_raw = apply_mask(blend, threshold)
        mult2 = tune_multipliers(masked_raw, y_val, maxiter=140)
        macro = float(f1_score(y_val, np.argmax(masked_raw * mult2, axis=1), average="macro", zero_division=0))
        print(f"[slm27-014] mask-then-retune: {macro:.4f}", flush=True)
        if macro > best["macro_f1"]:
            best = {"macro_f1": macro, "mode": best["mode"] + "_retuned"}
            preds_final = np.argmax(masked_raw * mult2, axis=1)
        else:
            preds_final = np.argmax(apply_mask(blend_tuned, threshold), axis=1)
    else:
        preds_final = np.argmax(blend_tuned, axis=1)

    # Optional bigram-prior mixing on final scores.
    if prior_val is not None:
        base_final = apply_mask(blend_tuned, float(best["mode"].split("_")[1])) if best["mode"].startswith("margin") else blend_tuned
        for alpha in [0.1, 0.2]:
            mixed = base_final * np.power(np.maximum(prior_val, 1e-9), alpha)
            macro = float(f1_score(y_val, np.argmax(mixed, axis=1), average="macro", zero_division=0))
            mask_results[f"prior_alpha_{alpha}"] = macro
            print(f"[slm27-014] prior alpha={alpha}: {macro:.4f}", flush=True)
            if macro > best["macro_f1"]:
                best = {"macro_f1": macro, "mode": f"mask+prior_{alpha}"}
                preds_final = np.argmax(mixed, axis=1)

    report = classification_report(
        y_val, preds_final, labels=list(range(len(ALL_ACTIONS))), target_names=ALL_ACTIONS,
        output_dict=True, zero_division=0,
    )
    result["mask_results"] = mask_results
    result["best"] = best
    result["best_per_class_f1"] = {label: report[label]["f1-score"] for label in ALL_ACTIONS}
    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best, "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
