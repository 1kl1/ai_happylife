import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier, SGDClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, MaxAbsScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
CACHE_DIR = ROOT / "experiments" / "slm27-common" / "prob_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

FAMILIES = {
    "modify": ["apply_patch", "edit_file", "write_file"],
    "search": ["glob_pattern", "grep_search", "list_directory", "read_file", "web_search"],
    "execute": ["lint_or_typecheck", "run_bash", "run_tests"],
    "communicate": ["ask_user", "plan_task", "respond_only"],
}
ACTION_TO_FAMILY = {action: family for family, actions in FAMILIES.items() for action in actions}


def softmax(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def align_scores(model, x, n_classes):
    if hasattr(model, "predict_proba"):
        raw = model.predict_proba(x)
        out = np.zeros((x.shape[0], n_classes), dtype=np.float32)
        for col, label in enumerate(model.classes_):
            out[:, int(label)] = raw[:, col]
        return out
    raw = model.decision_function(x)
    if raw.ndim == 1:
        raw = np.vstack([-raw, raw]).T
    out = np.zeros((x.shape[0], n_classes), dtype=np.float32)
    for col, label in enumerate(model.classes_):
        out[:, int(label)] = raw[:, col]
    return softmax(out)


def tune_multipliers(scores, y_true, maxiter=80):
    def loss(log_weights):
        weights = np.exp(log_weights)
        preds = np.argmax(scores * weights, axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    res = minimize(loss, np.zeros(scores.shape[1]), method="Powell", options={"maxiter": maxiter, "disp": False})
    weights = np.exp(res.x)
    return weights / weights.mean()


def main():
    start = time.time()
    ids, samples, labels = base.load_data()
    classes = base.ALL_ACTIONS
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    y = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)
    family_labels = np.asarray([ACTION_TO_FAMILY[label] for label in labels])
    family_encoder = LabelEncoder()
    y_family = family_encoder.fit_transform(family_labels)
    family_names = list(family_encoder.classes_)
    family_to_action_ids = {
        family: np.asarray([label_to_id[action] for action in actions], dtype=np.int64)
        for family, actions in FAMILIES.items()
    }

    texts_current = [base.build_text(sample, "current") for sample in samples]
    texts_rich = [base.build_text(sample, "rich") for sample in samples]
    dicts = [base.dict_features(sample, sample_id, text) for sample, sample_id, text in zip(samples, ids, texts_rich)]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(y)), y))
    y_val = y[val_idx]

    print("[slm27-010] vectorizing shared features...", flush=True)
    rich_word = TfidfVectorizer(max_features=45000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    rich_char = TfidfVectorizer(max_features=45000, min_df=3, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    curr_word = TfidfVectorizer(max_features=25000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    dict_vec = DictVectorizer()
    scaler = MaxAbsScaler()
    x_rich_word = rich_word.fit_transform(texts_rich)
    x_rich_char = rich_char.fit_transform(texts_rich)
    x_curr_word = curr_word.fit_transform(texts_current)
    x_dict = scaler.fit_transform(dict_vec.fit_transform(dicts))
    x_full = hstack([x_rich_word, x_rich_char, x_curr_word, x_dict], format="csr")
    x_lean = hstack([x_rich_word, x_dict], format="csr")
    print(f"[slm27-010] shared_shape={x_full.shape} elapsed={time.time()-start:.0f}s", flush=True)

    scores = {}

    # --- GPU XGBoost on a reduced feature set (full 115k blows past VRAM histograms) ---
    xgb_word = TfidfVectorizer(max_features=20000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    xgb_char = TfidfVectorizer(max_features=12000, min_df=5, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    xgb_curr = TfidfVectorizer(max_features=8000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    x_xgb = hstack(
        [
            xgb_word.fit_transform(texts_rich),
            xgb_char.fit_transform(texts_rich),
            xgb_curr.fit_transform(texts_current),
            x_dict,
        ],
        format="csr",
    )
    print(f"[slm27-010] xgb_shape={x_xgb.shape}", flush=True)
    counts = np.bincount(y[train_idx], minlength=len(classes)).astype(np.float64)
    class_w = (len(train_idx) / (len(classes) * np.maximum(counts, 1.0))) ** 0.75
    sample_w = class_w[y[train_idx]]
    xgb_model = xgb.XGBClassifier(
        device="cuda",
        tree_method="hist",
        max_bin=128,
        n_estimators=550,
        learning_rate=0.08,
        max_depth=7,
        min_child_weight=4.0,
        colsample_bytree=0.5,
        subsample=0.85,
        reg_lambda=1.5,
        reg_alpha=0.2,
        objective="multi:softprob",
        num_class=len(classes),
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=8,
        verbosity=1,
    )
    print("[slm27-010] fitting xgb_gpu...", flush=True)
    t0 = time.time()
    xgb_model.fit(x_xgb[train_idx], y[train_idx], sample_weight=sample_w)
    print(f"[slm27-010] xgb fit took {time.time()-t0:.0f}s", flush=True)
    scores["xgb_gpu"] = xgb_model.predict_proba(x_xgb[val_idx]).astype(np.float32)

    # --- Linear models (same specs as slm27-001 best trio) ---
    linear_specs = {
        "sgd_log_full": (
            SGDClassifier(
                loss="log_loss", alpha=2e-5, penalty="elasticnet", l1_ratio=0.08,
                class_weight="balanced", max_iter=18, tol=1e-4, random_state=42, n_jobs=-1,
            ),
            x_full,
        ),
        "linear_svc_full": (
            LinearSVC(C=0.72, class_weight="balanced", random_state=42, dual="auto", max_iter=4000),
            x_full,
        ),
        "ridge_lean": (
            RidgeClassifier(alpha=1.2, class_weight="balanced"),
            x_lean,
        ),
    }
    for name, (model, x_mat) in linear_specs.items():
        print(f"[slm27-010] fitting {name}...", flush=True)
        model.fit(x_mat[train_idx], y[train_idx])
        scores[name] = align_scores(model, x_mat[val_idx], len(classes))

    print("[slm27-010] fitting family router...", flush=True)
    family_model = LinearSVC(C=0.8, class_weight="balanced", random_state=42, dual="auto", max_iter=3500)
    family_model.fit(x_full[train_idx], y_family[train_idx])
    family_scores = align_scores(family_model, x_full[val_idx], len(family_names))

    # --- Persist the aligned probability cache for later stacking experiments ---
    np.savez_compressed(
        CACHE_DIR / "fold1_scores.npz",
        val_idx=val_idx,
        y_val=y_val,
        family_scores=family_scores,
        family_names=np.asarray(family_names),
        classes=np.asarray(classes),
        **{f"score_{name}": mat for name, mat in scores.items()},
    )
    print(f"[slm27-010] cached probs to {CACHE_DIR / 'fold1_scores.npz'}", flush=True)

    result = {
        "experiment_id": "slm27-010",
        "description": "GPU XGBoost on rich features plus linear trio, cached probs, blend and family-mask evaluation.",
        "feature_shape_full": list(x_full.shape),
        "models": {},
    }

    for name, mat in scores.items():
        preds = np.argmax(mat, axis=1)
        macro = float(f1_score(y_val, preds, average="macro", zero_division=0))
        mult = tune_multipliers(mat, y_val)
        tuned = float(f1_score(y_val, np.argmax(mat * mult, axis=1), average="macro", zero_division=0))
        result["models"][name] = {"macro_f1": macro, "tuned_macro_f1": tuned}
        print(f"[slm27-010] {name}: macro={macro:.4f} tuned={tuned:.4f}", flush=True)

    # --- Blend weight search across all four models ---
    names = list(scores)
    rng = np.random.default_rng(42)
    candidates = [np.ones(len(names), dtype=np.float32)]
    candidates += [np.eye(len(names), dtype=np.float32)[i] for i in range(len(names))]
    candidates += [rng.dirichlet(np.ones(len(names)) * 1.3).astype(np.float32) for _ in range(120)]
    best_blend = {"macro_f1": -1.0}
    for weights in candidates:
        weights = weights / max(float(weights.sum()), 1e-12)
        blend = sum(float(w) * scores[name] for w, name in zip(weights, names))
        preds = np.argmax(blend, axis=1)
        macro = float(f1_score(y_val, preds, average="macro", zero_division=0))
        if macro > best_blend["macro_f1"]:
            best_blend = {
                "macro_f1": macro,
                "model_weights": {name: float(w) for w, name in zip(weights, names)},
            }
    print(f"[slm27-010] best raw blend={best_blend['macro_f1']:.4f} {best_blend['model_weights']}", flush=True)

    weights = np.asarray([best_blend["model_weights"][name] for name in names], dtype=np.float32)
    blend = sum(float(w) * scores[name] for w, name in zip(weights, names))
    mult = tune_multipliers(blend, y_val, maxiter=120)
    blend_tuned = blend * mult
    tuned_macro = float(f1_score(y_val, np.argmax(blend_tuned, axis=1), average="macro", zero_division=0))
    best_blend["tuned_macro_f1"] = tuned_macro
    best_blend["multipliers"] = {classes[i]: float(mult[i]) for i in range(len(classes))}
    print(f"[slm27-010] tuned blend={tuned_macro:.4f}", flush=True)

    # --- Family mask on top of tuned blend ---
    family_pred = np.argmax(family_scores, axis=1)
    sorted_fam = np.sort(family_scores, axis=1)
    margins = sorted_fam[:, -1] - sorted_fam[:, -2]
    mask_results = {}
    best_mask = {"macro_f1": tuned_macro, "mode": "no_mask"}
    for threshold in [0.0, 0.08, 0.12, 0.16, 0.2, 0.26]:
        masked = blend_tuned.copy()
        apply_rows = margins >= threshold
        for family, action_ids in family_to_action_ids.items():
            fam_id = family_names.index(family)
            rows = np.where(apply_rows & (family_pred == fam_id))[0]
            if len(rows) == 0:
                continue
            block = np.full(masked.shape[1], 0.05, dtype=np.float32)
            block[action_ids] = 1.0
            masked[rows] *= block
        macro = float(f1_score(y_val, np.argmax(masked, axis=1), average="macro", zero_division=0))
        mask_results[f"margin_{threshold}"] = macro
        print(f"[slm27-010] mask margin={threshold}: {macro:.4f}", flush=True)
        if macro > best_mask["macro_f1"]:
            best_mask = {"macro_f1": macro, "mode": f"margin_{threshold}"}

    # Re-tune multipliers after best mask.
    if best_mask["mode"] != "no_mask":
        threshold = float(best_mask["mode"].split("_")[1])
        masked = blend.copy()
        apply_rows = margins >= threshold
        for family, action_ids in family_to_action_ids.items():
            fam_id = family_names.index(family)
            rows = np.where(apply_rows & (family_pred == fam_id))[0]
            if len(rows) == 0:
                continue
            block = np.full(masked.shape[1], 0.05, dtype=np.float32)
            block[action_ids] = 1.0
            masked[rows] *= block
        mult2 = tune_multipliers(masked, y_val, maxiter=120)
        final_macro = float(f1_score(y_val, np.argmax(masked * mult2, axis=1), average="macro", zero_division=0))
        print(f"[slm27-010] mask-then-tune: {final_macro:.4f}", flush=True)
        if final_macro > best_mask["macro_f1"]:
            best_mask = {"macro_f1": final_macro, "mode": best_mask["mode"] + "_retuned"}
            preds_final = np.argmax(masked * mult2, axis=1)
        else:
            masked_t = blend_tuned.copy()
            apply_rows = margins >= threshold
            for family, action_ids in family_to_action_ids.items():
                fam_id = family_names.index(family)
                rows = np.where(apply_rows & (family_pred == fam_id))[0]
                if len(rows) == 0:
                    continue
                block = np.full(masked_t.shape[1], 0.05, dtype=np.float32)
                block[action_ids] = 1.0
                masked_t[rows] *= block
            preds_final = np.argmax(masked_t, axis=1)
    else:
        preds_final = np.argmax(blend_tuned, axis=1)

    report = classification_report(
        y_val, preds_final, labels=list(range(len(classes))), target_names=classes,
        output_dict=True, zero_division=0,
    )
    result["best_blend"] = best_blend
    result["mask_results"] = mask_results
    result["best"] = best_mask
    result["best_per_class_f1"] = {label: report[label]["f1-score"] for label in classes}
    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best_mask, "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
