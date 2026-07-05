import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, f1_score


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
RECIPE = "deploy_5"  # klue_v4 + deberta_v4 + xgb_gpu + ridge_lean_v2 + linear_svc_full_v2
FOLD2_TRANSFORMERS = {
    "klue_v4": "slm27-023-klue-v4-fold2",
    "deberta_v4": "slm27-025-deberta-v4-fold2",
}


def normalize_rows(mat):
    mat = np.maximum(mat.astype(np.float64), 1e-9)
    return (mat / mat.sum(axis=1, keepdims=True)).astype(np.float32)


def main():
    start = time.time()
    pruned = json.loads(PRUNED_METRICS.read_text(encoding="utf-8"))
    recipe = pruned["subsets"][RECIPE]
    weights = recipe["weights"]
    mult = np.asarray([recipe["multipliers"][a] for a in ALL_ACTIONS], dtype=np.float32)

    c2 = np.load(CACHE_DIR / "fold2_scores.npz", allow_pickle=True)
    val_idx2 = c2["val_idx"]
    y2 = c2["y_val"]
    scores2 = {
        key.removeprefix("score_"): normalize_rows(c2[key])
        for key in c2.files
        if key.startswith("score_")
    }
    for name, folder in FOLD2_TRANSFORMERS.items():
        tdir = ROOT / "experiments" / folder
        tidx = np.load(tdir / "val_idx.npy")
        assert np.array_equal(tidx, val_idx2), f"{name} fold-2 val_idx mismatch"
        scores2[name] = normalize_rows(np.load(tdir / "val_probs.npy"))

    missing = [m for m in weights if m not in scores2]
    if missing:
        raise SystemExit(f"missing fold-2 members: {missing}")

    wsum = sum(weights.values())
    blend2 = sum((w / wsum) * scores2[name] for name, w in weights.items())
    raw2 = float(f1_score(y2, np.argmax(blend2, axis=1), average="macro", zero_division=0))
    final2 = float(f1_score(y2, np.argmax(blend2 * mult, axis=1), average="macro", zero_division=0))
    fold1 = recipe["tuned_macro_f1"]
    print(f"[slm27-026] fold1={fold1:.4f} fold2 raw={raw2:.4f} fold2 frozen-mult={final2:.4f} gap={fold1-final2:+.4f}", flush=True)

    report = classification_report(
        y2, np.argmax(blend2 * mult, axis=1), labels=list(range(len(ALL_ACTIONS))),
        target_names=ALL_ACTIONS, output_dict=True, zero_division=0,
    )
    result = {
        "experiment_id": "slm27-026",
        "description": "Honest fold-2 validation of the frozen deploy_5 recipe (weights+multipliers tuned on fold-1 only).",
        "recipe": RECIPE,
        "fold1_tuned_macro_f1": fold1,
        "fold2_raw_macro_f1": raw2,
        "fold2_frozen_macro_f1": final2,
        "gap": round(fold1 - final2, 4),
        "per_class_f1_fold2": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
