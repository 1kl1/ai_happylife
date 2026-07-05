import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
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
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"
V2_PATH = ROOT / "experiments" / "slm27-012-korean-cross-features" / "run_exp.py"
BLEND_METRICS = ROOT / "experiments" / "slm27-014-grand-blend" / "metrics.json"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
spec2 = importlib.util.spec_from_file_location("slm27_v2", V2_PATH)
v2 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(v2)

ALL_ACTIONS = base.ALL_ACTIONS
FAMILIES = {
    "modify": ["apply_patch", "edit_file", "write_file"],
    "search": ["glob_pattern", "grep_search", "list_directory", "read_file", "web_search"],
    "execute": ["lint_or_typecheck", "run_bash", "run_tests"],
    "communicate": ["ask_user", "plan_task", "respond_only"],
}
MASK_THRESHOLD = 0.2
MASK_DAMP = 0.05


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


def build_mask_applier(family_scores, family_names, label_to_id):
    family_pred = np.argmax(family_scores, axis=1)
    sorted_fam = np.sort(family_scores, axis=1)
    margins = sorted_fam[:, -1] - sorted_fam[:, -2]
    family_to_action_ids = {
        family: np.asarray([label_to_id[a] for a in actions], dtype=np.int64)
        for family, actions in FAMILIES.items()
    }

    def apply_mask(mat):
        masked = mat.copy()
        rows_on = margins >= MASK_THRESHOLD
        for family, action_ids in family_to_action_ids.items():
            fam_id = family_names.index(family)
            rows = np.where(rows_on & (family_pred == fam_id))[0]
            if len(rows) == 0:
                continue
            block = np.full(masked.shape[1], MASK_DAMP, dtype=np.float32)
            block[action_ids] = 1.0
            masked[rows] *= block
        return masked

    return apply_mask


def main():
    start = time.time()
    ids, samples, labels = base.load_data()
    classes = ALL_ACTIONS
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    y = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(len(y)), y))
    _, val1_idx = splits[0]
    train2_idx, val2_idx = splits[1]
    y_val2 = y[val2_idx]

    # ---------- Step 1: reconstruct the frozen fold-1 recipe from caches ----------
    c1 = np.load(CACHE_DIR / "fold1_scores.npz", allow_pickle=True)
    c2 = np.load(CACHE_DIR / "fold1_scores_v2.npz", allow_pickle=True)
    y_val1 = c1["y_val"]
    scores1 = {}
    for cache in (c1, c2):
        for key in cache.files:
            if key.startswith("score_"):
                scores1[key.removeprefix("score_")] = normalize_rows(cache[key])
    blend_meta = json.loads(BLEND_METRICS.read_text(encoding="utf-8"))
    weights = {k: float(w) for k, w in blend_meta["best_blend"]["model_weights"].items() if k in scores1}
    wsum = sum(weights.values())
    weights = {k: w / wsum for k, w in weights.items()}

    blend1 = sum(w * scores1[name] for name, w in weights.items())
    apply_mask1 = build_mask_applier(c1["family_scores"], [str(x) for x in c1["family_names"]], label_to_id)
    masked1 = apply_mask1(blend1)
    frozen_mult = tune_multipliers(masked1, y_val1)
    fold1_macro = float(f1_score(y_val1, np.argmax(masked1 * frozen_mult, axis=1), average="macro", zero_division=0))
    print(f"[slm27-015] fold1 frozen recipe reproduced: {fold1_macro:.4f}", flush=True)

    # ---------- Step 2: rebuild features and refit every member on fold 2 ----------
    texts_current = [base.build_text(sample, "current") for sample in samples]
    texts_rich = [base.build_text(sample, "rich") for sample in samples]
    dicts = [base.dict_features(sample, sample_id, text) for sample, sample_id, text in zip(samples, ids, texts_rich)]
    cross = [v2.prompt_cross_features(sample, sample_id) for sample, sample_id in zip(samples, ids)]
    merged_dicts = [{**d, **c} for d, c in zip(dicts, cross)]

    print("[slm27-015] vectorizing v1 features...", flush=True)
    rich_word = TfidfVectorizer(max_features=45000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    rich_char = TfidfVectorizer(max_features=45000, min_df=3, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    curr_word = TfidfVectorizer(max_features=25000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    dict_vec_v1 = DictVectorizer()
    scaler_v1 = MaxAbsScaler()
    x_rich_word = rich_word.fit_transform(texts_rich)
    x_rich_char = rich_char.fit_transform(texts_rich)
    x_curr_word = curr_word.fit_transform(texts_current)
    x_dict_v1 = scaler_v1.fit_transform(dict_vec_v1.fit_transform(dicts))
    x_full_v1 = hstack([x_rich_word, x_rich_char, x_curr_word, x_dict_v1], format="csr")
    x_lean_v1 = hstack([x_rich_word, x_dict_v1], format="csr")

    print("[slm27-015] vectorizing v2 features...", flush=True)
    prior_lookup = v2.build_bigram_prior(y, samples, train2_idx, len(classes))
    prior_all = np.vstack([prior_lookup(sample) for sample in samples]).astype(np.float32)
    log_prior = np.log(np.maximum(prior_all, 1e-9))
    dict_vec_v2 = DictVectorizer()
    scaler_v2 = MaxAbsScaler()
    x_dict_v2 = scaler_v2.fit_transform(dict_vec_v2.fit_transform(merged_dicts))
    x_prior = csr_matrix(log_prior - log_prior.mean(axis=1, keepdims=True))
    x_full_v2 = hstack([x_rich_word, x_rich_char, x_curr_word, x_dict_v2, x_prior], format="csr")
    x_lean_v2 = hstack([x_rich_word, x_dict_v2, x_prior], format="csr")

    xgb_word = TfidfVectorizer(max_features=20000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    xgb_char = TfidfVectorizer(max_features=12000, min_df=5, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    xgb_curr = TfidfVectorizer(max_features=8000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    x_xgb = hstack(
        [
            xgb_word.fit_transform(texts_rich),
            xgb_char.fit_transform(texts_rich),
            xgb_curr.fit_transform(texts_current),
            x_dict_v1,
        ],
        format="csr",
    )
    print(f"[slm27-015] features ready elapsed={time.time()-start:.0f}s", flush=True)

    member_specs = {
        "xgb_gpu": None,  # handled separately
        "sgd_log_full": (
            SGDClassifier(loss="log_loss", alpha=2e-5, penalty="elasticnet", l1_ratio=0.08,
                          class_weight="balanced", max_iter=18, tol=1e-4, random_state=42, n_jobs=-1),
            x_full_v1,
        ),
        "linear_svc_full": (
            LinearSVC(C=0.72, class_weight="balanced", random_state=42, dual="auto", max_iter=4000),
            x_full_v1,
        ),
        "ridge_lean": (RidgeClassifier(alpha=1.2, class_weight="balanced"), x_lean_v1),
        "sgd_log_full_v2": (
            SGDClassifier(loss="log_loss", alpha=2e-5, penalty="elasticnet", l1_ratio=0.08,
                          class_weight="balanced", max_iter=18, tol=1e-4, random_state=42, n_jobs=-1),
            x_full_v2,
        ),
        "linear_svc_full_v2": (
            LinearSVC(C=0.72, class_weight="balanced", random_state=42, dual="auto", max_iter=4000),
            x_full_v2,
        ),
        "ridge_lean_v2": (RidgeClassifier(alpha=1.2, class_weight="balanced"), x_lean_v2),
    }

    scores2 = {}

    counts = np.bincount(y[train2_idx], minlength=len(classes)).astype(np.float64)
    class_w = (len(train2_idx) / (len(classes) * np.maximum(counts, 1.0))) ** 0.75
    sample_w = class_w[y[train2_idx]]
    xgb_model = xgb.XGBClassifier(
        device="cuda", tree_method="hist", max_bin=128, n_estimators=550, learning_rate=0.08,
        max_depth=7, min_child_weight=4.0, colsample_bytree=0.5, subsample=0.85,
        reg_lambda=1.5, reg_alpha=0.2, objective="multi:softprob", num_class=len(classes),
        eval_metric="mlogloss", random_state=42, n_jobs=8,
    )
    print("[slm27-015] fitting xgb_gpu on fold2...", flush=True)
    xgb_model.fit(x_xgb[train2_idx], y[train2_idx], sample_weight=sample_w)
    scores2["xgb_gpu"] = normalize_rows(xgb_model.predict_proba(x_xgb[val2_idx]))

    for name, spec_pair in member_specs.items():
        if spec_pair is None:
            continue
        model, x_mat = spec_pair
        if weights.get(name, 0.0) <= 0.0:
            print(f"[slm27-015] skip {name} (zero weight)", flush=True)
            continue
        print(f"[slm27-015] fitting {name} on fold2...", flush=True)
        model.fit(x_mat[train2_idx], y[train2_idx])
        scores2[name] = normalize_rows(align_scores(model, x_mat[val2_idx], len(classes)))

    print("[slm27-015] fitting family router on fold2...", flush=True)
    family_labels = np.asarray([FAMILIES_LOOKUP[label] for label in labels])
    family_encoder = LabelEncoder()
    y_family = family_encoder.fit_transform(family_labels)
    family_model = LinearSVC(C=0.8, class_weight="balanced", random_state=42, dual="auto", max_iter=3500)
    family_model.fit(x_full_v1[train2_idx], y_family[train2_idx])
    family_scores2 = align_scores(family_model, x_full_v1[val2_idx], len(family_encoder.classes_))

    np.savez_compressed(
        CACHE_DIR / "fold2_scores.npz",
        val_idx=val2_idx,
        y_val=y_val2,
        family_scores=family_scores2,
        family_names=np.asarray(list(family_encoder.classes_)),
        classes=np.asarray(classes),
        **{f"score_{name}": mat for name, mat in scores2.items()},
    )

    # ---------- Step 3: apply the FROZEN recipe to fold 2 ----------
    active = {name: w for name, w in weights.items() if name in scores2}
    asum = sum(active.values())
    blend2 = sum((w / asum) * scores2[name] for name, w in active.items())
    apply_mask2 = build_mask_applier(family_scores2, list(family_encoder.classes_), label_to_id)
    masked2 = apply_mask2(blend2)
    final2 = masked2 * frozen_mult
    fold2_macro = float(f1_score(y_val2, np.argmax(final2, axis=1), average="macro", zero_division=0))
    raw2 = float(f1_score(y_val2, np.argmax(blend2, axis=1), average="macro", zero_division=0))
    masked2_only = float(f1_score(y_val2, np.argmax(masked2, axis=1), average="macro", zero_division=0))
    print(f"[slm27-015] fold2 raw={raw2:.4f} masked={masked2_only:.4f} frozen-mult={fold2_macro:.4f}", flush=True)

    report = classification_report(
        y_val2, np.argmax(final2, axis=1), labels=list(range(len(classes))), target_names=classes,
        output_dict=True, zero_division=0,
    )
    result = {
        "experiment_id": "slm27-015",
        "description": "Fold-2 generalization check of the frozen fold-1 grand-blend recipe (weights, mask 0.2, multipliers).",
        "fold1_reproduced_macro_f1": fold1_macro,
        "fold2_raw_blend": raw2,
        "fold2_masked": masked2_only,
        "fold2_frozen_recipe": fold2_macro,
        "overfit_gap": round(fold1_macro - fold2_macro, 4),
        "per_class_f1_fold2": {label: report[label]["f1-score"] for label in classes},
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


FAMILIES_LOOKUP = {action: family for family, actions in FAMILIES.items() for action in actions}


if __name__ == "__main__":
    main()
