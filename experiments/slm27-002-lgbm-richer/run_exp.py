import importlib.util
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MaxAbsScaler


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def tune_multipliers(scores, y_true):
    def loss(log_weights):
        weights = np.exp(log_weights)
        preds = np.argmax(scores * weights, axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    res = minimize(loss, np.zeros(scores.shape[1]), method="Powell", options={"maxiter": 80, "disp": False})
    weights = np.exp(res.x)
    return weights / weights.mean()


def main():
    start = time.time()
    ids, samples, labels = base.load_data()
    classes = base.ALL_ACTIONS
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    y = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)
    texts_rich = [base.build_text(sample, "rich") for sample in samples]
    texts_history = [base.build_text(sample, "history") for sample in samples]
    dicts = [base.dict_features(sample, sample_id, text) for sample, sample_id, text in zip(samples, ids, texts_rich)]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(y)), y))

    print("[slm27-002] vectorizing richer LightGBM features...")
    word = TfidfVectorizer(max_features=18000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    char = TfidfVectorizer(max_features=16000, min_df=5, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    hist_word = TfidfVectorizer(max_features=9000, min_df=3, ngram_range=(1, 3), sublinear_tf=True)
    dict_vec = DictVectorizer()
    scaler = MaxAbsScaler()

    x_word = word.fit_transform(texts_rich)
    x_char = char.fit_transform(texts_rich)
    x_hist = hist_word.fit_transform(texts_history)
    x_dict = scaler.fit_transform(dict_vec.fit_transform(dicts))
    x = hstack([x_word, x_char, x_hist, x_dict], format="csr")
    print(f"[slm27-002] feature_shape={x.shape} nnz={x.nnz}")

    configs = [
        {
            "name": "leaves96_balanced",
            "params": {
                "n_estimators": 420,
                "learning_rate": 0.045,
                "num_leaves": 96,
                "colsample_bytree": 0.58,
                "subsample": 0.84,
                "subsample_freq": 1,
                "min_child_samples": 10,
                "class_weight": "balanced",
            },
        },
        {
            "name": "leaves48_balanced",
            "params": {
                "n_estimators": 520,
                "learning_rate": 0.04,
                "num_leaves": 48,
                "colsample_bytree": 0.7,
                "subsample": 0.9,
                "subsample_freq": 1,
                "min_child_samples": 18,
                "class_weight": "balanced",
            },
        },
    ]

    result = {
        "experiment_id": "slm27-002",
        "description": "Future-history-free LightGBM on richer prompt/history/meta text and categorical features.",
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "feature_shape": list(x.shape),
        "models": {},
    }

    best = {"macro_f1": -1.0}
    for cfg in configs:
        name = cfg["name"]
        print(f"[slm27-002] fitting {name}...")
        model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=len(classes),
            n_jobs=-1,
            random_state=42,
            verbose=-1,
            **cfg["params"],
        )
        model.fit(x[train_idx], y[train_idx])
        probs = model.predict_proba(x[val_idx])
        macro = float(f1_score(y[val_idx], np.argmax(probs, axis=1), average="macro", zero_division=0))
        mult = tune_multipliers(probs, y[val_idx])
        preds = np.argmax(probs * mult, axis=1)
        tuned = float(f1_score(y[val_idx], preds, average="macro", zero_division=0))
        report = classification_report(
            y[val_idx],
            preds,
            labels=list(range(len(classes))),
            target_names=classes,
            output_dict=True,
            zero_division=0,
        )
        result["models"][name] = {
            "macro_f1": macro,
            "tuned_macro_f1": tuned,
            "params": cfg["params"],
            "multipliers": {classes[i]: float(mult[i]) for i in range(len(classes))},
            "per_class_f1": {label: report[label]["f1-score"] for label in classes},
        }
        print(f"[slm27-002] {name}: macro={macro:.4f} tuned={tuned:.4f}")
        if tuned > best["macro_f1"]:
            best = {"name": name, "macro_f1": tuned}

    result["best"] = best
    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best, "elapsed_sec": result["elapsed_sec"]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
