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
from sklearn.naive_bayes import ComplementNB
from sklearn.preprocessing import MaxAbsScaler


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def eval_preds(name, y_true, preds, classes, result):
    macro = float(f1_score(y_true, preds, average="macro", zero_division=0))
    report = classification_report(
        y_true,
        preds,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    result["models"][name] = {
        "macro_f1": macro,
        "per_class_f1": {label: report[label]["f1-score"] for label in classes},
    }
    print(f"[slm27-005] {name}: macro={macro:.4f}", flush=True)
    return macro


def main():
    start = time.time()
    ids, samples, labels = base.load_data()
    classes = base.ALL_ACTIONS
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    y = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)
    texts = [base.build_text(sample, "rich") for sample in samples]
    dicts = [base.dict_features(sample, sample_id, text) for sample, sample_id, text in zip(samples, ids, texts)]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(y)), y))
    y_train, y_val = y[train_idx], y[val_idx]
    print("[slm27-005] vectorizing...", flush=True)
    word = TfidfVectorizer(max_features=35000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    char = TfidfVectorizer(max_features=30000, min_df=3, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    dict_vec = DictVectorizer()
    scaler = MaxAbsScaler()
    x = hstack(
        [
            word.fit_transform(texts),
            char.fit_transform(texts),
            scaler.fit_transform(dict_vec.fit_transform(dicts)),
        ],
        format="csr",
    )
    print(f"[slm27-005] feature_shape={x.shape}", flush=True)

    result = {
        "experiment_id": "slm27-005",
        "description": "Quick future-history-free smoke test for rich TF-IDF linear/Naive Bayes models.",
        "feature_shape": list(x.shape),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "models": {},
    }
    best = {"name": None, "macro_f1": -1.0}
    models = [
        (
            "sgd_log_balanced",
            SGDClassifier(
                loss="log_loss",
                alpha=1.5e-5,
                penalty="l2",
                class_weight="balanced",
                max_iter=12,
                tol=1e-4,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        ("complement_nb_015", ComplementNB(alpha=0.15)),
        ("complement_nb_05", ComplementNB(alpha=0.5)),
    ]
    for name, model in models:
        print(f"[slm27-005] fitting {name}...", flush=True)
        model.fit(x[train_idx], y_train)
        preds = model.predict(x[val_idx])
        macro = eval_preds(name, y_val, preds, classes, result)
        if macro > best["macro_f1"]:
            best = {"name": name, "macro_f1": macro}

    result["best"] = best
    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best, "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
