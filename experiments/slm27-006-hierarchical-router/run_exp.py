import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, MaxAbsScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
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


def decision_scores(model, x, n_classes):
    raw = model.decision_function(x)
    if raw.ndim == 1:
        raw = np.vstack([-raw, raw]).T
    out = np.zeros((x.shape[0], n_classes), dtype=np.float32)
    for col, label in enumerate(model.classes_):
        out[:, int(label)] = raw[:, col]
    return out


def fit_svc(name, x_train, y_train):
    print(f"[slm27-006] fitting {name} n={x_train.shape[0]}", flush=True)
    model = LinearSVC(C=0.8, class_weight="balanced", random_state=42, dual="auto", max_iter=3500)
    model.fit(x_train, y_train)
    return model


def main():
    start = time.time()
    ids, samples, labels = base.load_data()
    classes = base.ALL_ACTIONS
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    y = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)
    family_labels = np.asarray([ACTION_TO_FAMILY[label] for label in labels])
    family_encoder = LabelEncoder()
    y_family = family_encoder.fit_transform(family_labels)

    texts_rich = [base.build_text(sample, "rich") for sample in samples]
    texts_current = [base.build_text(sample, "current") for sample in samples]
    dicts = [base.dict_features(sample, sample_id, text) for sample, sample_id, text in zip(samples, ids, texts_rich)]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(y)), y))

    print("[slm27-006] vectorizing...", flush=True)
    word = TfidfVectorizer(max_features=42000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    char = TfidfVectorizer(max_features=30000, min_df=3, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    curr = TfidfVectorizer(max_features=22000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    dict_vec = DictVectorizer()
    scaler = MaxAbsScaler()
    x = hstack(
        [
            word.fit_transform(texts_rich),
            char.fit_transform(texts_rich),
            curr.fit_transform(texts_current),
            scaler.fit_transform(dict_vec.fit_transform(dicts)),
        ],
        format="csr",
    )
    print(f"[slm27-006] feature_shape={x.shape}", flush=True)

    result = {
        "experiment_id": "slm27-006",
        "description": "Future-history-free hierarchical family router plus within-family action classifiers.",
        "feature_shape": list(x.shape),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
    }

    family_model = fit_svc("family_router", x[train_idx], y_family[train_idx])
    family_pred = family_model.predict(x[val_idx])
    family_macro = float(f1_score(y_family[val_idx], family_pred, average="macro", zero_division=0))
    result["family_macro_f1"] = family_macro
    print(f"[slm27-006] family_macro={family_macro:.4f}", flush=True)

    # A strong all-class SGD model supplies fallback and a comparable baseline.
    all_model = SGDClassifier(
        loss="log_loss",
        alpha=1.7e-5,
        penalty="elasticnet",
        l1_ratio=0.06,
        class_weight="balanced",
        max_iter=18,
        tol=1e-4,
        random_state=43,
        n_jobs=-1,
    )
    print("[slm27-006] fitting all-class fallback...", flush=True)
    all_model.fit(x[train_idx], y[train_idx])
    all_probs = all_model.predict_proba(x[val_idx])
    all_preds = np.argmax(all_probs, axis=1)
    result["all_sgd_macro_f1"] = float(f1_score(y[val_idx], all_preds, average="macro", zero_division=0))
    print(f"[slm27-006] all_sgd_macro={result['all_sgd_macro_f1']:.4f}", flush=True)

    family_models = {}
    family_action_ids = {}
    for family, actions in FAMILIES.items():
        action_ids = np.asarray([label_to_id[action] for action in actions], dtype=np.int64)
        mask = np.isin(y[train_idx], action_ids)
        local_train_idx = train_idx[mask]
        local_y = y[local_train_idx]
        local_map = {action_id: local for local, action_id in enumerate(action_ids)}
        local_y = np.asarray([local_map[int(v)] for v in local_y], dtype=np.int64)
        family_models[family] = fit_svc(f"{family}_specialist", x[local_train_idx], local_y)
        family_action_ids[family] = action_ids

    hierarchical_preds = []
    mixed_preds = []
    family_names = list(family_encoder.classes_)
    for row, fam_id in enumerate(family_pred):
        family = family_names[int(fam_id)]
        specialist = family_models[family]
        scores = decision_scores(specialist, x[val_idx[row : row + 1]], len(family_action_ids[family]))
        local_pred = int(np.argmax(scores, axis=1)[0])
        action_pred = int(family_action_ids[family][local_pred])
        hierarchical_preds.append(action_pred)

        # Use the specialist only when the all-class model agrees on the family, or when
        # the all-class confidence is low enough that routing can help.
        all_pred = int(all_preds[row])
        all_family = ACTION_TO_FAMILY[classes[all_pred]]
        all_conf = float(np.max(all_probs[row]))
        if all_family == family or all_conf < 0.42:
            mixed_preds.append(action_pred)
        else:
            mixed_preds.append(all_pred)

    hierarchical_preds = np.asarray(hierarchical_preds, dtype=np.int64)
    mixed_preds = np.asarray(mixed_preds, dtype=np.int64)
    result["hierarchical_macro_f1"] = float(f1_score(y[val_idx], hierarchical_preds, average="macro", zero_division=0))
    result["mixed_macro_f1"] = float(f1_score(y[val_idx], mixed_preds, average="macro", zero_division=0))
    report = classification_report(
        y[val_idx],
        mixed_preds,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    result["mixed_per_class_f1"] = {label: report[label]["f1-score"] for label in classes}
    result["elapsed_sec"] = round(time.time() - start, 2)
    print(
        json.dumps(
            {
                "family_macro": result["family_macro_f1"],
                "all_sgd_macro": result["all_sgd_macro_f1"],
                "hierarchical_macro": result["hierarchical_macro_f1"],
                "mixed_macro": result["mixed_macro_f1"],
                "elapsed_sec": result["elapsed_sec"],
            },
            indent=2,
        ),
        flush=True,
    )
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
