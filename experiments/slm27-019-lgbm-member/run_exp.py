import importlib.util
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MaxAbsScaler


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
CACHE_DIR = ROOT / "experiments" / "slm27-common" / "prob_cache"
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"
V2_PATH = ROOT / "experiments" / "slm27-012-korean-cross-features" / "run_exp.py"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
spec2 = importlib.util.spec_from_file_location("slm27_v2", V2_PATH)
v2 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(v2)


def main():
    start = time.time()
    ids, samples, labels = base.load_data()
    classes = base.ALL_ACTIONS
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

    print("[slm27-019] vectorizing (reduced set + v2 dict)...", flush=True)
    word = TfidfVectorizer(max_features=20000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    char = TfidfVectorizer(max_features=12000, min_df=5, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    curr = TfidfVectorizer(max_features=8000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    dict_vec = DictVectorizer()
    scaler = MaxAbsScaler()
    x = hstack(
        [
            word.fit_transform(texts_rich),
            char.fit_transform(texts_rich),
            curr.fit_transform(texts_current),
            scaler.fit_transform(dict_vec.fit_transform(merged_dicts)),
        ],
        format="csr",
    ).astype(np.float32)
    print(f"[slm27-019] shape={x.shape} elapsed={time.time()-start:.0f}s", flush=True)

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(classes),
        n_estimators=420,
        learning_rate=0.06,
        num_leaves=96,
        colsample_bytree=0.5,
        subsample=0.85,
        subsample_freq=1,
        min_child_samples=12,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    print("[slm27-019] fitting lgbm...", flush=True)
    model.fit(x[train_idx], y[train_idx])
    probs = model.predict_proba(x[val_idx]).astype(np.float32)
    macro = float(f1_score(y_val, np.argmax(probs, axis=1), average="macro", zero_division=0))
    print(f"[slm27-019] lgbm macro={macro:.4f} elapsed={time.time()-start:.0f}s", flush=True)

    np.savez_compressed(
        CACHE_DIR / "fold1_scores_lgbm.npz",
        val_idx=val_idx,
        y_val=y_val,
        classes=np.asarray(classes),
        score_lgbm=probs,
    )

    result = {
        "experiment_id": "slm27-019",
        "description": "LightGBM CPU member on reduced rich features + v2 dict for tree diversity.",
        "macro_f1": macro,
        "feature_shape": list(x.shape),
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
