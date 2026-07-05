import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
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


def load_fold(path):
    cache = np.load(path, allow_pickle=True)
    scores = {
        key.removeprefix("score_"): normalize_rows(cache[key])
        for key in cache.files
        if key.startswith("score_")
    }
    return cache, scores


def build_features(scores, members, family):
    feats = [np.log(scores[m]) for m in members]
    feats.append(family)
    return np.hstack(feats).astype(np.float32)


def main():
    start = time.time()
    c1, s1 = load_fold(CACHE_DIR / "fold1_scores.npz")
    c1b, s1b = load_fold(CACHE_DIR / "fold1_scores_v2.npz")
    s1.update(s1b)
    c2, s2 = load_fold(CACHE_DIR / "fold2_scores.npz")
    y1 = c1["y_val"]
    y2 = c2["y_val"]

    members = sorted(set(s1) & set(s2))
    print(f"[slm27-020] common members: {members}", flush=True)
    fam1 = c1["family_scores"].astype(np.float32)
    fam2 = c2["family_scores"].astype(np.float32)

    x_train = build_features(s2, members, fam2)  # train stacker on fold-2 probs
    x_test = build_features(s1, members, fam1)   # evaluate on fold-1

    result = {
        "experiment_id": "slm27-020",
        "description": "Cross-fold stacking: LogReg meta-learner trained on fold-2 member probs, evaluated on fold-1.",
        "members": members,
        "variants": {},
    }
    best = {"macro_f1": -1.0}
    for c_reg in (0.5, 1.5, 4.0):
        for weight in (None, "balanced"):
            name = f"logreg_C{c_reg}_{weight or 'plain'}"
            model = LogisticRegression(C=c_reg, class_weight=weight, max_iter=900, n_jobs=-1)
            model.fit(x_train, y2)
            probs = model.predict_proba(x_test)
            macro = float(f1_score(y1, np.argmax(probs, axis=1), average="macro", zero_division=0))
            # Multipliers tuned on the TRAIN fold (fold-2), applied frozen to fold-1.
            train_probs = model.predict_proba(x_train)
            mult = tune_multipliers(train_probs, y2)
            tuned = float(f1_score(y1, np.argmax(probs * mult, axis=1), average="macro", zero_division=0))
            result["variants"][name] = {"fold1_macro": macro, "fold1_frozen_mult": tuned}
            print(f"[slm27-020] {name}: fold1={macro:.4f} frozen-mult={tuned:.4f}", flush=True)
            for score, tag in ((macro, "raw"), (tuned, "mult")):
                if score > best["macro_f1"]:
                    best = {"macro_f1": score, "mode": f"{name}_{tag}"}
                    best_probs = probs * (mult if tag == "mult" else 1.0)

    preds = np.argmax(best_probs, axis=1)
    report = classification_report(
        y1, preds, labels=list(range(len(ALL_ACTIONS))), target_names=ALL_ACTIONS,
        output_dict=True, zero_division=0,
    )
    result["best"] = best
    result["best_per_class_f1"] = {label: report[label]["f1-score"] for label in ALL_ACTIONS}
    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best, "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
