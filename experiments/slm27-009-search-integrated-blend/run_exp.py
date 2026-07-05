import importlib.util
import json
import time
from pathlib import Path

import numpy as np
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
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"
METRICS_001 = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "metrics.json"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

FAMILIES = {
    "modify": ["apply_patch", "edit_file", "write_file"],
    "search": ["glob_pattern", "grep_search", "list_directory", "read_file", "web_search"],
    "execute": ["lint_or_typecheck", "run_bash", "run_tests"],
    "communicate": ["ask_user", "plan_task", "respond_only"],
}
SEARCH_ACTIONS = FAMILIES["search"]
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
    search_ids = np.asarray([label_to_id[action] for action in SEARCH_ACTIONS], dtype=np.int64)
    search_local = {action_id: idx for idx, action_id in enumerate(search_ids)}

    texts_current = [base.build_text(sample, "current") for sample in samples]
    texts_rich = [base.build_text(sample, "rich") for sample in samples]
    dicts = [base.dict_features(sample, sample_id, text) for sample, sample_id, text in zip(samples, ids, texts_rich)]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(y)), y))

    print("[slm27-009] vectorizing shared features...", flush=True)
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
    print(f"[slm27-009] shared_shape={x_full.shape}", flush=True)

    models = {
        "sgd_log_full": (
            SGDClassifier(
                loss="log_loss",
                alpha=2e-5,
                penalty="elasticnet",
                l1_ratio=0.08,
                class_weight="balanced",
                max_iter=18,
                tol=1e-4,
                random_state=42,
                n_jobs=-1,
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
    scores = {}
    for name, (model, x_mat) in models.items():
        print(f"[slm27-009] fitting {name}...", flush=True)
        model.fit(x_mat[train_idx], y[train_idx])
        scores[name] = align_scores(model, x_mat[val_idx], len(classes))

    print("[slm27-009] fitting family router...", flush=True)
    family_model = LinearSVC(C=0.8, class_weight="balanced", random_state=42, dual="auto", max_iter=3500)
    family_model.fit(x_full[train_idx], y_family[train_idx])
    family_scores = align_scores(family_model, x_full[val_idx], len(family_names))
    family_pred = np.argmax(family_scores, axis=1)
    margins = np.sort(family_scores, axis=1)[:, -1] - np.sort(family_scores, axis=1)[:, -2]

    print("[slm27-009] vectorizing and fitting search specialist...", flush=True)
    search_word = TfidfVectorizer(max_features=28000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    search_char = TfidfVectorizer(max_features=42000, min_df=3, analyzer="char_wb", ngram_range=(3, 6), sublinear_tf=True)
    x_search = hstack(
        [
            search_word.fit_transform(texts_rich),
            search_char.fit_transform(texts_current),
            x_dict,
        ],
        format="csr",
    )
    search_train_idx = np.asarray([i for i in train_idx if y[i] in set(search_ids)], dtype=np.int64)
    y_search_train = np.asarray([search_local[int(y[i])] for i in search_train_idx], dtype=np.int64)
    search_model = LinearSVC(C=0.8, class_weight="balanced", random_state=42, dual="auto", max_iter=3500)
    search_model.fit(x_search[search_train_idx], y_search_train)
    search_scores_all = align_scores(search_model, x_search[val_idx], len(search_ids))
    search_pred_global = search_ids[np.argmax(search_scores_all, axis=1)]

    previous = json.loads(METRICS_001.read_text(encoding="utf-8"))
    prev_weights = previous["best_blend"]["model_weights"]
    prev_multipliers = np.asarray([previous["best_blend"]["multipliers"][action] for action in classes], dtype=np.float32)
    used_weight_sum = sum(prev_weights.get(name, 0.0) for name in scores)
    blend = sum((prev_weights.get(name, 0.0) / used_weight_sum) * scores[name] for name in scores) * prev_multipliers

    result = {
        "experiment_id": "slm27-009",
        "description": "Family-masked linear blend with a dedicated rich SVC search-family specialist.",
        "base": {},
        "variants": {},
    }
    best = {"macro_f1": -1.0, "mode": None}

    def score_variant(mode, preds):
        nonlocal best
        macro = float(f1_score(y[val_idx], preds, average="macro", zero_division=0))
        result["variants"][mode] = macro
        print(f"[slm27-009] {mode} macro={macro:.4f}", flush=True)
        if macro > best["macro_f1"]:
            best = {"macro_f1": macro, "mode": mode}

    base_preds = np.argmax(blend, axis=1)
    score_variant("base_blend", base_preds)

    for threshold in [0.0, 0.08, 0.12, 0.16, 0.2]:
        masked = blend.copy()
        for row, fam_id in enumerate(family_pred):
            if margins[row] < threshold:
                continue
            family = family_names[int(fam_id)]
            allowed = set(int(v) for v in family_to_action_ids[family])
            for col in range(masked.shape[1]):
                if col not in allowed:
                    masked[row, col] *= 0.05
        score_variant(f"family_mask_margin_{threshold}", np.argmax(masked, axis=1))

    for threshold in [0.0, 0.08, 0.12, 0.16, 0.2, 0.28]:
        preds = np.argmax(blend, axis=1)
        for row, fam_id in enumerate(family_pred):
            if margins[row] < threshold:
                continue
            if family_names[int(fam_id)] == "search":
                preds[row] = int(search_pred_global[row])
        score_variant(f"search_replace_margin_{threshold}", preds)

    for threshold in [0.0, 0.08, 0.12, 0.16, 0.2]:
        masked = blend.copy()
        for row, fam_id in enumerate(family_pred):
            if margins[row] < threshold:
                continue
            family = family_names[int(fam_id)]
            allowed = set(int(v) for v in family_to_action_ids[family])
            for col in range(masked.shape[1]):
                if col not in allowed:
                    masked[row, col] *= 0.05
            if family == "search":
                masked[row, search_ids] = search_scores_all[row] * np.max(masked[row, search_ids])
        score_variant(f"mask_plus_search_scores_{threshold}", np.argmax(masked, axis=1))

    best_preds = base_preds
    # Recompute only the simple best modes used above for per-class reporting.
    if best["mode"].startswith("search_replace_margin_"):
        threshold = float(best["mode"].split("_")[-1])
        best_preds = np.argmax(blend, axis=1)
        for row, fam_id in enumerate(family_pred):
            if margins[row] >= threshold and family_names[int(fam_id)] == "search":
                best_preds[row] = int(search_pred_global[row])
    elif best["mode"].startswith("family_mask_margin_"):
        threshold = float(best["mode"].split("_")[-1])
        best_scores = blend.copy()
        for row, fam_id in enumerate(family_pred):
            if margins[row] < threshold:
                continue
            family = family_names[int(fam_id)]
            allowed = set(int(v) for v in family_to_action_ids[family])
            for col in range(best_scores.shape[1]):
                if col not in allowed:
                    best_scores[row, col] *= 0.05
        best_preds = np.argmax(best_scores, axis=1)

    report = classification_report(
        y[val_idx],
        best_preds,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    result["best"] = best
    result["best_per_class_f1"] = {label: report[label]["f1-score"] for label in classes}
    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best, "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
