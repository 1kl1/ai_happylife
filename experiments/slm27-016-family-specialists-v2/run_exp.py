import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MaxAbsScaler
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


def softmax(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def align_scores(model, x, n_classes):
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


def tune_multipliers(scores, y_true, maxiter=110):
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
    classes = ALL_ACTIONS
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    y = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)

    texts_current = [base.build_text(sample, "current") for sample in samples]
    texts_rich = [base.build_text(sample, "rich") for sample in samples]
    dicts = [base.dict_features(sample, sample_id, text) for sample, sample_id, text in zip(samples, ids, texts_rich)]
    cross = [v2.prompt_cross_features(sample, sample_id) for sample, sample_id in zip(samples, ids)]
    merged_dicts = [{**d, **c} for d, c in zip(dicts, cross)]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(y)), y))
    y_val = y[val_idx]

    # --- Rebuild the slm27-014 best blend from caches ---
    c1 = np.load(CACHE_DIR / "fold1_scores.npz", allow_pickle=True)
    c2 = np.load(CACHE_DIR / "fold1_scores_v2.npz", allow_pickle=True)
    assert np.array_equal(c1["val_idx"], val_idx) and np.array_equal(c2["val_idx"], val_idx)
    scores = {}
    for cache in (c1, c2):
        for key in cache.files:
            if key.startswith("score_"):
                scores[key.removeprefix("score_")] = normalize_rows(cache[key])
    blend_meta = json.loads(BLEND_METRICS.read_text(encoding="utf-8"))
    weights = blend_meta["best_blend"]["model_weights"]
    blend = sum(float(w) * scores[name] for name, w in weights.items() if name in scores and w > 0)
    family_scores = c1["family_scores"]
    family_names = [str(x) for x in c1["family_names"]]
    family_pred = np.argmax(family_scores, axis=1)
    sorted_fam = np.sort(family_scores, axis=1)
    margins = sorted_fam[:, -1] - sorted_fam[:, -2]
    family_to_action_ids = {
        family: np.asarray([label_to_id[a] for a in actions], dtype=np.int64)
        for family, actions in FAMILIES.items()
    }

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

    THRESH = 0.2
    masked_raw = apply_mask(blend, THRESH)
    mult = tune_multipliers(masked_raw, y_val, maxiter=140)
    base_scores = masked_raw * mult
    base_macro = float(f1_score(y_val, np.argmax(base_scores, axis=1), average="macro", zero_division=0))
    print(f"[slm27-016] reproduced base masked blend: {base_macro:.4f}", flush=True)

    # --- Specialist features ---
    print("[slm27-016] vectorizing specialist features...", flush=True)
    sp_word = TfidfVectorizer(max_features=30000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    sp_char = TfidfVectorizer(max_features=40000, min_df=3, analyzer="char_wb", ngram_range=(3, 6), sublinear_tf=True)
    dict_vec = DictVectorizer()
    scaler = MaxAbsScaler()
    x_word = sp_word.fit_transform(texts_rich)
    x_char = sp_char.fit_transform([c + " || " + r for c, r in zip(texts_current, texts_rich)])
    x_dict = scaler.fit_transform(dict_vec.fit_transform(merged_dicts))
    x_sp = hstack([x_word, x_char, x_dict], format="csr")
    print(f"[slm27-016] specialist shape={x_sp.shape}", flush=True)

    result = {
        "experiment_id": "slm27-016",
        "description": "Search and communicate family specialists (v2 features) injected into the slm27-014 masked blend.",
        "base_masked_blend": base_macro,
        "specialists": {},
        "injection": {},
    }

    final_scores = base_scores.copy()
    best = {"macro_f1": base_macro, "mode": "base"}
    for family in ("search", "communicate"):
        action_ids = family_to_action_ids[family]
        local = {int(a): i for i, a in enumerate(action_ids)}
        rows_train = np.asarray([i for i in train_idx if int(y[i]) in local], dtype=np.int64)
        y_local = np.asarray([local[int(y[i])] for i in rows_train], dtype=np.int64)
        model = LinearSVC(C=0.8, class_weight="balanced", random_state=42, dual="auto", max_iter=4000)
        print(f"[slm27-016] fitting {family} specialist on {len(rows_train)} rows...", flush=True)
        model.fit(x_sp[rows_train], y_local)
        sp_scores = align_scores(model, x_sp[val_idx], len(action_ids))

        fam_rows = np.asarray(
            [r for r in range(len(val_idx)) if int(y_val[r]) in local], dtype=np.int64
        )
        local_true = np.asarray([local[int(y_val[r])] for r in fam_rows])
        local_pred = np.argmax(sp_scores[fam_rows], axis=1)
        sp_macro = float(f1_score(local_true, local_pred, average="macro", zero_division=0))
        result["specialists"][family] = {"within_family_macro_f1": sp_macro}
        print(f"[slm27-016] {family} specialist within-family macro={sp_macro:.4f}", flush=True)

        fam_id = family_names.index(family)
        inject_rows = np.where((margins >= THRESH) & (family_pred == fam_id))[0]
        for beta in [0.2, 0.35, 0.5, 0.65]:
            mixed = final_scores.copy()
            block = mixed[np.ix_(inject_rows, action_ids)]
            block_norm = block / np.maximum(block.sum(axis=1, keepdims=True), 1e-12)
            row_mass = block.sum(axis=1, keepdims=True)
            mixed[np.ix_(inject_rows, action_ids)] = (
                (1.0 - beta) * block_norm + beta * sp_scores[inject_rows]
            ) * row_mass
            macro = float(f1_score(y_val, np.argmax(mixed, axis=1), average="macro", zero_division=0))
            result["injection"][f"{family}_beta_{beta}"] = macro
            print(f"[slm27-016] inject {family} beta={beta}: {macro:.4f}", flush=True)
            if macro > best["macro_f1"]:
                best = {"macro_f1": macro, "mode": f"{family}_beta_{beta}"}
        # Keep the best injection for this family before moving to the next.
        if best["mode"].startswith(family):
            beta = float(best["mode"].split("_")[-1])
            block = final_scores[np.ix_(inject_rows, action_ids)]
            block_norm = block / np.maximum(block.sum(axis=1, keepdims=True), 1e-12)
            row_mass = block.sum(axis=1, keepdims=True)
            final_scores[np.ix_(inject_rows, action_ids)] = (
                (1.0 - beta) * block_norm + beta * sp_scores[inject_rows]
            ) * row_mass

    mult2 = tune_multipliers(final_scores, y_val, maxiter=120)
    final_macro = float(f1_score(y_val, np.argmax(final_scores * mult2, axis=1), average="macro", zero_division=0))
    print(f"[slm27-016] final retuned: {final_macro:.4f}", flush=True)
    if final_macro > best["macro_f1"]:
        best = {"macro_f1": final_macro, "mode": "injected_retuned"}
        preds_final = np.argmax(final_scores * mult2, axis=1)
    else:
        preds_final = np.argmax(final_scores, axis=1)

    report = classification_report(
        y_val, preds_final, labels=list(range(len(classes))), target_names=classes,
        output_dict=True, zero_division=0,
    )
    result["best"] = best
    result["best_per_class_f1"] = {label: report[label]["f1-score"] for label in classes}
    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best, "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
