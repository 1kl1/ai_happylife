import importlib.util
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def block_topk_predict(x_train, y_train, x_val, classes, k=17, block_size=512):
    preds = []
    priors = Counter(y_train)
    prior_weight = np.asarray([1.0 / np.sqrt(priors[i]) for i in range(len(classes))], dtype=np.float32)
    for start in range(0, x_val.shape[0], block_size):
        stop = min(start + block_size, x_val.shape[0])
        sims = x_val[start:stop] @ x_train.T
        sims = sims.toarray()
        if k < sims.shape[1]:
            top_idx = np.argpartition(sims, -k, axis=1)[:, -k:]
        else:
            top_idx = np.tile(np.arange(sims.shape[1]), (sims.shape[0], 1))
        row_idx = np.arange(top_idx.shape[0])[:, None]
        top_sim = sims[row_idx, top_idx]
        top_y = y_train[top_idx]
        for sim_row, y_row in zip(top_sim, top_y):
            score = np.zeros(len(classes), dtype=np.float32)
            for sim, label in zip(sim_row, y_row):
                score[int(label)] += max(float(sim), 0.0) ** 2 * prior_weight[int(label)]
            preds.append(int(np.argmax(score)))
    return np.asarray(preds, dtype=np.int64)


def main():
    start_time = time.time()
    ids, samples, labels = base.load_data()
    classes = base.ALL_ACTIONS
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    y = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)
    texts_current = [base.build_text(sample, "current") for sample in samples]
    texts_history = [base.build_text(sample, "history") for sample in samples]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(y)), y))

    print("[slm27-004] vectorizing nearest-neighbor spaces...")
    current_word = TfidfVectorizer(max_features=50000, min_df=2, ngram_range=(1, 3), sublinear_tf=True)
    current_char = TfidfVectorizer(max_features=60000, min_df=3, analyzer="char_wb", ngram_range=(3, 6), sublinear_tf=True)
    history_word = TfidfVectorizer(max_features=35000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)

    x = hstack(
        [
            current_word.fit_transform(texts_current),
            current_char.fit_transform(texts_current),
            history_word.fit_transform(texts_history),
        ],
        format="csr",
    )
    x = normalize(x, norm="l2", axis=1, copy=False)
    x_train = x[train_idx]
    x_val = x[val_idx]
    y_train = y[train_idx]
    y_val = y[val_idx]
    print(f"[slm27-004] feature_shape={x.shape} nnz={x.nnz}")

    result = {
        "experiment_id": "slm27-004",
        "description": "Future-history-free TF-IDF nearest-neighbor classifier for repeated synthetic prompt/history templates.",
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "feature_shape": list(x.shape),
        "ks": {},
    }
    best = {"macro_f1": -1.0}
    for k in [3, 5, 9, 17, 33]:
        print(f"[slm27-004] predicting k={k}...")
        preds = block_topk_predict(x_train, y_train, x_val, classes, k=k)
        macro = float(f1_score(y_val, preds, average="macro", zero_division=0))
        report = classification_report(
            y_val,
            preds,
            labels=list(range(len(classes))),
            target_names=classes,
            output_dict=True,
            zero_division=0,
        )
        result["ks"][str(k)] = {
            "macro_f1": macro,
            "per_class_f1": {label: report[label]["f1-score"] for label in classes},
        }
        print(f"[slm27-004] k={k} macro={macro:.4f}")
        if macro > best["macro_f1"]:
            best = {"k": k, "macro_f1": macro}

    result["best"] = best
    result["elapsed_sec"] = round(time.time() - start_time, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best, "elapsed_sec": result["elapsed_sec"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
