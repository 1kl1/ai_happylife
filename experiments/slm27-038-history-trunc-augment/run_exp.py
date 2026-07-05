"""Rule-based surface augmentation A/B test on the fast linear testbed (LinearSVC v2 features).

Augment minority/weak classes in the fold-1 TRAIN split only; evaluate on the untouched fold-1 val.
"""
import importlib.util
import json
import random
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
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"
V2_PATH = ROOT / "experiments" / "slm27-012-korean-cross-features" / "run_exp.py"
AUG_PATH = ROOT / "experiments" / "slm27-common" / "augment_lib.py"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
spec2 = importlib.util.spec_from_file_location("slm27_v2", V2_PATH)
v2 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(v2)
spec3 = importlib.util.spec_from_file_location("augment_lib", AUG_PATH)
aug = importlib.util.module_from_spec(spec3)
spec3.loader.exec_module(aug)

ALL_ACTIONS = base.ALL_ACTIONS
# Classes to augment and copies per row (weak/minority classes get more).
AUG_PLAN = {
    "web_search": 3,
    "ask_user": 2,
    "plan_task": 2,
    "lint_or_typecheck": 2,
    "list_directory": 2,
    "glob_pattern": 1,
    "grep_search": 1,
    "read_file": 1,
}


def tune_multipliers(scores, y_true, maxiter=110):
    def loss(log_weights):
        preds = np.argmax(scores * np.exp(log_weights), axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    res = minimize(loss, np.zeros(scores.shape[1]), method="Powell", options={"maxiter": maxiter, "disp": False})
    return np.exp(res.x)


def softmax(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def featurize(samples_list, ids_list):
    texts_current = [base.build_text(s, "current") for s in samples_list]
    texts_rich = [base.build_text(s, "rich") for s in samples_list]
    dicts = [base.dict_features(s, sid, t) for s, sid, t in zip(samples_list, ids_list, texts_rich)]
    cross = [v2.prompt_cross_features(s, sid) for s, sid in zip(samples_list, ids_list)]
    merged = [{**d, **c} for d, c in zip(dicts, cross)]
    return texts_current, texts_rich, merged


def main():
    start = time.time()
    ids, samples, labels = base.load_data()
    label_to_id = {a: i for i, a in enumerate(ALL_ACTIONS)}
    y = np.asarray([label_to_id[l] for l in labels], dtype=np.int64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(y)), y))
    y_val = y[val_idx]

    rng = random.Random(42)

    aug_samples, aug_ids, aug_labels = [], [], []
    for i in train_idx:
        action = labels[i]
        copies = AUG_PLAN.get(action, 0)
        hist = samples[i].get("history", []) or []
        if len(hist) < 4:
            continue
        for c in range(min(copies, 2)):
            drop = rng.randint(1, max(1, len(hist) // 2))
            new_sample = dict(samples[i])
            new_sample["history"] = hist[drop:]
            aug_samples.append(new_sample)
            aug_ids.append(f"{ids[i]}#ht{c}")
            aug_labels.append(y[i])
    print(f"[slm27-038] augmented rows={len(aug_samples)} (base train={len(train_idx)})", flush=True)

    all_samples = [samples[i] for i in train_idx] + aug_samples + [samples[i] for i in val_idx]
    all_ids = [ids[i] for i in train_idx] + aug_ids + [ids[i] for i in val_idx]
    n_train_base = len(train_idx)
    n_aug = len(aug_samples)
    n_val = len(val_idx)
    y_train_aug = np.concatenate([y[train_idx], np.asarray(aug_labels, dtype=np.int64)])

    print("[slm27-038] featurizing...", flush=True)
    texts_current, texts_rich, merged = featurize(all_samples, all_ids)
    prior_lookup = v2.build_bigram_prior(y, samples, train_idx, len(ALL_ACTIONS))
    prior_rows = np.vstack([prior_lookup(s) for s in all_samples]).astype(np.float32)
    log_prior = np.log(np.maximum(prior_rows, 1e-9))

    rich_word = TfidfVectorizer(max_features=45000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    rich_char = TfidfVectorizer(max_features=45000, min_df=3, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    curr_word = TfidfVectorizer(max_features=25000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    dict_vec = DictVectorizer()
    scaler = MaxAbsScaler()
    # Fit vectorizers on base-train + augmented rows only (not val).
    fit_slice = slice(0, n_train_base + n_aug)
    x_rich_word = rich_word.fit(texts_rich[fit_slice]).transform(texts_rich)
    x_rich_char = rich_char.fit(texts_rich[fit_slice]).transform(texts_rich)
    x_curr_word = curr_word.fit(texts_current[fit_slice]).transform(texts_current)
    x_dict = scaler.fit(dict_vec.fit(merged[fit_slice]).transform(merged[fit_slice]))
    x_dict = scaler.transform(dict_vec.transform(merged))
    x_prior = csr_matrix(log_prior - log_prior.mean(axis=1, keepdims=True))
    x_full = hstack([x_rich_word, x_rich_char, x_curr_word, x_dict, x_prior], format="csr")
    print(f"[slm27-038] features={x_full.shape} elapsed={time.time()-start:.0f}s", flush=True)

    idx_train_all = np.arange(0, n_train_base + n_aug)
    idx_train_base = np.arange(0, n_train_base)
    idx_val = np.arange(n_train_base + n_aug, n_train_base + n_aug + n_val)

    result = {
        "experiment_id": "slm27-038",
        "description": "History-truncation augmentation (surface-preserving) A/B on LinearSVC v2 testbed.",
        "augmented_rows": n_aug,
        "aug_plan": AUG_PLAN,
        "variants": {},
    }

    for tag, rows, y_fit in (
        ("baseline", idx_train_base, y[train_idx]),
        ("augmented", idx_train_all, y_train_aug),
    ):
        print(f"[slm27-038] fitting svc ({tag}) on {len(rows)} rows...", flush=True)
        svc = LinearSVC(C=0.72, class_weight="balanced", random_state=42, dual="auto", max_iter=4000)
        svc.fit(x_full[rows], y_fit)
        scores = softmax(svc.decision_function(x_full[idx_val]))
        raw = float(f1_score(y_val, np.argmax(scores, axis=1), average="macro", zero_division=0))
        mult = tune_multipliers(scores, y_val)
        tuned = float(f1_score(y_val, np.argmax(scores * mult, axis=1), average="macro", zero_division=0))
        report = classification_report(
            y_val, np.argmax(scores * mult, axis=1), labels=list(range(len(ALL_ACTIONS))),
            target_names=ALL_ACTIONS, output_dict=True, zero_division=0,
        )
        result["variants"][tag] = {
            "raw_macro_f1": raw,
            "tuned_macro_f1": tuned,
            "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
        }
        print(f"[slm27-038] {tag}: raw={raw:.4f} tuned={tuned:.4f}", flush=True)

    delta = result["variants"]["augmented"]["tuned_macro_f1"] - result["variants"]["baseline"]["tuned_macro_f1"]
    result["delta_tuned"] = delta
    result["verdict"] = "promising" if delta > 0.002 else "no_gain"
    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"delta_tuned": delta, "verdict": result["verdict"], "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
