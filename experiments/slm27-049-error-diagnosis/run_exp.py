"""Diagnose remaining errors of the best student blend (twin_larges_s12_xgb) on fold-1."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import classification_report, confusion_matrix, f1_score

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


def main():
    c1 = np.load(CACHE_DIR / "fold1_scores.npz", allow_pickle=True)
    val_idx = c1["val_idx"]
    y = c1["y_val"]
    xgb = normalize_rows(c1["score_xgb_gpu"]).astype(np.float64)

    mats = {"xgb_gpu": xgb}
    for name, folder in [
        ("student_large", "slm27-043-distill-large"),
        ("student_large_s7", "slm27-046-distill-large-s7"),
        ("student_12ep", "slm27-045-distill-12ep"),
    ]:
        tdir = ROOT / "experiments" / folder
        assert np.array_equal(np.load(tdir / "val_idx.npy"), val_idx)
        mats[name] = normalize_rows(np.load(tdir / "val_probs.npy")).astype(np.float64)

    best = json.loads((ROOT / "experiments" / "slm27-044-student-blend" / "metrics.json").read_text(encoding="utf-8"))
    entry = best["subsets"]["twin_larges_s12_xgb"]
    blend = sum(entry["weights"][m] * mats[m] for m in entry["members"])

    def loss(log_w):
        return -f1_score(y, np.argmax(blend * np.exp(log_w), axis=1), average="macro", zero_division=0)

    res = minimize(loss, np.zeros(len(ALL_ACTIONS)), method="Powell", options={"maxiter": 140, "disp": False})
    mult = np.exp(res.x)
    preds = np.argmax(blend * mult, axis=1)
    macro = f1_score(y, preds, average="macro", zero_division=0)
    print(f"[diag] tuned macro={macro:.4f}")

    report = classification_report(y, preds, target_names=ALL_ACTIONS, zero_division=0, digits=3)
    print(report)

    cm = confusion_matrix(y, preds)
    print("[diag] top confusion pairs (true -> pred, count):")
    pairs = []
    for i in range(len(ALL_ACTIONS)):
        for j in range(len(ALL_ACTIONS)):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], ALL_ACTIONS[i], ALL_ACTIONS[j]))
    for count, t, p in sorted(pairs, reverse=True)[:20]:
        print(f"  {t:>18} -> {p:<18} {count}")

    # margin analysis: how confident are the errors?
    top2 = np.sort(blend * mult, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    err = preds != y
    print(f"[diag] err rate={err.mean():.4f}; median margin correct={np.median(margin[~err]):.4f} vs wrong={np.median(margin[err]):.4f}")
    with (OUT_DIR / "report.txt").open("w", encoding="utf-8") as f:
        f.write(f"tuned macro={macro:.4f}\n\n{report}\n")


if __name__ == "__main__":
    main()
