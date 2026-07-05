import importlib.util
import json
import time
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

SEARCH_ACTIONS = ["glob_pattern", "grep_search", "list_directory", "read_file", "web_search"]


def last_user_text(sample):
    users = [base.safe(item.get("content", "")) for item in (sample.get("history", []) or []) if item.get("role") == "user"]
    return "last_user " + (users[-1] if users else "") + " current " + base.safe(sample.get("current_prompt", ""))


def eval_model(name, model, x, train_idx, val_idx, y_train, y_val, local_actions, result):
    print(f"[slm27-008] fitting {name}...", flush=True)
    model.fit(x[train_idx], y_train)
    preds = model.predict(x[val_idx])
    macro = float(f1_score(y_val, preds, average="macro", zero_division=0))
    report = classification_report(
        y_val,
        preds,
        labels=list(range(len(local_actions))),
        target_names=local_actions,
        output_dict=True,
        zero_division=0,
    )
    result["models"][name] = {
        "macro_f1": macro,
        "per_class_f1": {label: report[label]["f1-score"] for label in local_actions},
    }
    print(f"[slm27-008] {name} macro={macro:.4f}", flush=True)
    return macro


def main():
    start = time.time()
    ids, samples, labels = base.load_data()
    search_set = set(SEARCH_ACTIONS)
    classes = base.ALL_ACTIONS
    global_label_to_id = {label: idx for idx, label in enumerate(classes)}
    y_global = np.asarray([global_label_to_id[label] for label in labels], dtype=np.int64)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    base_train_idx, base_val_idx = next(skf.split(np.zeros(len(y_global)), y_global))
    search_indices = np.asarray([i for i, label in enumerate(labels) if label in search_set], dtype=np.int64)
    local_label_to_id = {label: idx for idx, label in enumerate(SEARCH_ACTIONS)}
    y_local_all = np.asarray([local_label_to_id[labels[i]] for i in search_indices], dtype=np.int64)
    search_train_idx = np.asarray([i for i in base_train_idx if labels[i] in search_set], dtype=np.int64)
    search_val_idx = np.asarray([i for i in base_val_idx if labels[i] in search_set], dtype=np.int64)
    y_train = np.asarray([local_label_to_id[labels[i]] for i in search_train_idx], dtype=np.int64)
    y_val = np.asarray([local_label_to_id[labels[i]] for i in search_val_idx], dtype=np.int64)

    texts_current = [base.build_text(sample, "current") for sample in samples]
    texts_last = [last_user_text(sample) for sample in samples]
    texts_rich = [base.build_text(sample, "rich") for sample in samples]
    dicts = [base.dict_features(sample, sample_id, text) for sample, sample_id, text in zip(samples, ids, texts_rich)]

    print("[slm27-008] vectorizing search specialists...", flush=True)
    cur_word = TfidfVectorizer(max_features=28000, min_df=2, ngram_range=(1, 3), sublinear_tf=True)
    cur_char = TfidfVectorizer(max_features=42000, min_df=3, analyzer="char_wb", ngram_range=(3, 6), sublinear_tf=True)
    last_word = TfidfVectorizer(max_features=18000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    rich_word = TfidfVectorizer(max_features=28000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    dict_vec = DictVectorizer()
    scaler = MaxAbsScaler()
    x_cur = hstack([cur_word.fit_transform(texts_current), cur_char.fit_transform(texts_current)], format="csr")
    x_last = hstack([last_word.fit_transform(texts_last), cur_char.transform(texts_current)], format="csr")
    x_rich = hstack(
        [
            rich_word.fit_transform(texts_rich),
            cur_char.transform(texts_current),
            scaler.fit_transform(dict_vec.fit_transform(dicts)),
        ],
        format="csr",
    )
    print(f"[slm27-008] shapes cur={x_cur.shape} last={x_last.shape} rich={x_rich.shape}", flush=True)

    result = {
        "experiment_id": "slm27-008",
        "description": "Future-history-free specialist classifiers for the weak search family classes.",
        "search_train_samples": int(len(search_train_idx)),
        "search_val_samples": int(len(search_val_idx)),
        "actions": SEARCH_ACTIONS,
        "models": {},
    }
    specs = [
        ("cur_svc_c05", LinearSVC(C=0.5, class_weight="balanced", random_state=42, dual="auto", max_iter=3500), x_cur),
        ("cur_svc_c12", LinearSVC(C=1.2, class_weight="balanced", random_state=42, dual="auto", max_iter=3500), x_cur),
        ("last_svc_c08", LinearSVC(C=0.8, class_weight="balanced", random_state=42, dual="auto", max_iter=3500), x_last),
        ("rich_svc_c08", LinearSVC(C=0.8, class_weight="balanced", random_state=42, dual="auto", max_iter=3500), x_rich),
        (
            "cur_sgd",
            SGDClassifier(
                loss="log_loss",
                alpha=8e-6,
                penalty="elasticnet",
                l1_ratio=0.04,
                class_weight="balanced",
                max_iter=20,
                tol=1e-4,
                random_state=42,
                n_jobs=-1,
            ),
            x_cur,
        ),
        (
            "cur_logreg",
            LogisticRegression(
                C=2.0,
                solver="saga",
                penalty="l2",
                class_weight="balanced",
                max_iter=180,
                tol=1e-3,
                random_state=42,
                n_jobs=-1,
            ),
            x_cur,
        ),
    ]

    best = {"name": None, "macro_f1": -1.0}
    for name, model, x in specs:
        macro = eval_model(name, model, x, search_train_idx, search_val_idx, y_train, y_val, SEARCH_ACTIONS, result)
        if macro > best["macro_f1"]:
            best = {"name": name, "macro_f1": macro}

    result["best"] = best
    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best, "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
