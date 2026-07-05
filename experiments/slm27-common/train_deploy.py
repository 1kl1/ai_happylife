"""Train the deploy_6 recipe members on the FULL training set and package artifacts.

Members (fold-1 tuned recipe from slm27-024 metrics, subset deploy_6):
  - klue_v4        -> KLUE RoBERTa-base, rich_v4, 6 epochs, seed 42
  - klue_v4_12ep   -> KLUE RoBERTa-base, rich_v4, 8 epochs, seed 7 (diversity twin)
  - deberta_v4     -> DeBERTa-v3-small, rich_v4, 8 epochs, seed 42
  - xgb_gpu        -> XGBoost GPU on reduced rich features
  - ridge_lean_v2  -> RidgeClassifier on lean v2 features
  - linear_svc_full_v2 -> LinearSVC on full v2 features

Artifacts land in model/deploy/.
"""
import importlib.util
import json
import math
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
import xgboost as xgb
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

ROOT = Path(__file__).resolve().parents[2]
DEPLOY_DIR = ROOT / "model" / "deploy"
DEPLOY_DIR.mkdir(parents=True, exist_ok=True)
sys.path.append(str(ROOT / "experiments" / "slm26-common"))
from gpu_seqcls_runner import build_text as gpu_build_text  # noqa: E402
from gpu_seqcls_runner import class_weights, seed_everything  # noqa: E402

BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"
V2_PATH = ROOT / "experiments" / "slm27-012-korean-cross-features" / "run_exp.py"
PRUNED_METRICS = ROOT / "experiments" / "slm27-024-pruned-blend" / "metrics.json"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
spec2 = importlib.util.spec_from_file_location("slm27_v2", V2_PATH)
v2 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(v2)

ALL_ACTIONS = base.ALL_ACTIONS


class TextDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def finetune_transformer(model_path, texts, labels, out_dir, epochs, seed, lr, batch_size=96, max_length=288):
    device = torch.device("cuda:0")
    seed_everything(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    enc = tokenizer(texts, max_length=max_length, truncation=True, padding=False)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    loader = DataLoader(TextDataset(enc, labels), batch_size=batch_size, shuffle=True, collate_fn=collator, pin_memory=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=len(ALL_ACTIONS),
        id2label={i: a for i, a in enumerate(ALL_ACTIONS)},
        label2id={a: i for i, a in enumerate(ALL_ACTIONS)},
        local_files_only=True,
    )
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)

    weights = class_weights(labels, device, 0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(loader)) * epochs)
    warmup = int(total_steps * 0.06)

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    model.train()
    step_count = 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        running = 0.0
        for batch in loader:
            label_t = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**batch).logits
                ce = F.cross_entropy(logits, label_t, reduction="none")
                pt = torch.exp(-ce)
                loss = (weights[label_t] * ((1.0 - pt) ** 1.5) * ce).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += float(loss.detach().cpu())
            step_count += 1
        print(f"  epoch {epoch}/{epochs} loss={running / max(1, len(loader)):.4f} ({time.time()-t0:.0f}s)", flush=True)

    model.half()
    model.save_pretrained(out_dir, safe_serialization=True)
    tokenizer.save_pretrained(out_dir)
    del model
    torch.cuda.empty_cache()


def main():
    start = time.time()
    ids, samples, labels_str = base.load_data()
    label_to_id = {a: i for i, a in enumerate(ALL_ACTIONS)}
    y = np.asarray([label_to_id[l] for l in labels_str], dtype=np.int64)
    y_list = [int(v) for v in y]

    recipe = json.loads(PRUNED_METRICS.read_text(encoding="utf-8"))["subsets"]["deploy_6"]
    (DEPLOY_DIR / "recipe.json").write_text(
        json.dumps(
            {
                "members": recipe["members"],
                "weights": recipe["weights"],
                "multipliers": recipe["multipliers"],
                "classes": ALL_ACTIONS,
                "text_mode": "rich_v4",
                "max_length": 288,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---------- classical features on full train ----------
    print("[deploy] building classical features...", flush=True)
    texts_current = [base.build_text(s, "current") for s in samples]
    texts_rich = [base.build_text(s, "rich") for s in samples]
    dicts = [base.dict_features(s, sid, t) for s, sid, t in zip(samples, ids, texts_rich)]
    cross = [v2.prompt_cross_features(s, sid) for s, sid in zip(samples, ids)]
    merged = [{**d, **c} for d, c in zip(dicts, cross)]

    prior_lookup = v2.build_bigram_prior(y, samples, np.arange(len(y)), len(ALL_ACTIONS))
    prior_all = np.vstack([prior_lookup(s) for s in samples]).astype(np.float32)
    log_prior = np.log(np.maximum(prior_all, 1e-9))

    rich_word = TfidfVectorizer(max_features=45000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    rich_char = TfidfVectorizer(max_features=45000, min_df=3, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    curr_word = TfidfVectorizer(max_features=25000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    dict_vec = DictVectorizer()
    scaler = MaxAbsScaler()
    x_rich_word = rich_word.fit_transform(texts_rich)
    x_rich_char = rich_char.fit_transform(texts_rich)
    x_curr_word = curr_word.fit_transform(texts_current)
    x_dict = scaler.fit_transform(dict_vec.fit_transform(merged))
    x_prior = csr_matrix(log_prior - log_prior.mean(axis=1, keepdims=True))
    x_full_v2 = hstack([x_rich_word, x_rich_char, x_curr_word, x_dict, x_prior], format="csr")
    x_lean_v2 = hstack([x_rich_word, x_dict, x_prior], format="csr")

    xgb_word = TfidfVectorizer(max_features=20000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    xgb_char = TfidfVectorizer(max_features=12000, min_df=5, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    xgb_curr = TfidfVectorizer(max_features=8000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
    # NOTE: the fold-1 xgb member used the v1 dict (no cross features); keep that exact recipe.
    dict_vec_v1 = DictVectorizer()
    scaler_v1 = MaxAbsScaler()
    x_dict_v1 = scaler_v1.fit_transform(dict_vec_v1.fit_transform(dicts))
    x_xgb = hstack(
        [
            xgb_word.fit_transform(texts_rich),
            xgb_char.fit_transform(texts_rich),
            xgb_curr.fit_transform(texts_current),
            x_dict_v1,
        ],
        format="csr",
    )

    print("[deploy] fitting xgb_gpu on full train...", flush=True)
    counts = np.bincount(y, minlength=len(ALL_ACTIONS)).astype(np.float64)
    class_w = (len(y) / (len(ALL_ACTIONS) * np.maximum(counts, 1.0))) ** 0.75
    xgb_model = xgb.XGBClassifier(
        device="cuda", tree_method="hist", max_bin=128, n_estimators=550, learning_rate=0.08,
        max_depth=7, min_child_weight=4.0, colsample_bytree=0.5, subsample=0.85,
        reg_lambda=1.5, reg_alpha=0.2, objective="multi:softprob", num_class=len(ALL_ACTIONS),
        eval_metric="mlogloss", random_state=42, n_jobs=8,
    )
    xgb_model.fit(x_xgb, y, sample_weight=class_w[y])
    xgb_model.get_booster().save_model(str(DEPLOY_DIR / "xgb_model.ubj"))

    print("[deploy] fitting ridge_lean_v2 / linear_svc_full_v2 on full train...", flush=True)
    ridge = RidgeClassifier(alpha=1.2, class_weight="balanced")
    ridge.fit(x_lean_v2, y)
    svc = LinearSVC(C=0.72, class_weight="balanced", random_state=42, dual="auto", max_iter=4000)
    svc.fit(x_full_v2, y)

    joblib.dump(
        {
            "rich_word": rich_word, "rich_char": rich_char, "curr_word": curr_word,
            "dict_vec": dict_vec, "scaler": scaler,
            "dict_vec_v1": dict_vec_v1, "scaler_v1": scaler_v1,
            "xgb_word": xgb_word, "xgb_char": xgb_char, "xgb_curr": xgb_curr,
            "ridge_lean_v2": ridge, "linear_svc_full_v2": svc,
        },
        DEPLOY_DIR / "classical.joblib",
        compress=3,
    )
    # The prior lookup closure is not picklable; persist its tables explicitly.
    global_counts = np.bincount(y, minlength=len(ALL_ACTIONS)).astype(np.float64)
    global_dist = (global_counts / global_counts.sum()).tolist()
    from collections import defaultdict

    table = defaultdict(lambda: np.zeros(len(ALL_ACTIONS)))
    for i in range(len(y)):
        acts = base.assistant_actions(samples[i])
        last1 = acts[-1] if acts else "none"
        last2 = acts[-2] if len(acts) > 1 else "none"
        table[f"{last2}>{last1}"][y[i]] += 1.0
    priors = {
        key: ((cnt + 4.0 * np.asarray(global_dist)) / (cnt.sum() + 4.0)).tolist()
        for key, cnt in table.items()
    }
    (DEPLOY_DIR / "bigram_prior.json").write_text(
        json.dumps({"global": global_dist, "table": priors}), encoding="utf-8"
    )

    # ---------- transformers on full train ----------
    texts_v4 = [gpu_build_text(s, "rich_v4") for s in samples]
    jobs = [
        ("klue_v4", ROOT / "hf_models" / "klue__roberta-base", 6, 42, 3e-5),
        ("klue_v4_12ep", ROOT / "hf_models" / "klue__roberta-base", 8, 7, 3e-5),
        ("deberta_v4", ROOT / "hf_models" / "microsoft__deberta-v3-small", 8, 42, 4e-5),
    ]
    for name, path, epochs, seed, lr in jobs:
        out = DEPLOY_DIR / name
        print(f"[deploy] fine-tuning {name} ({epochs}ep seed{seed})...", flush=True)
        finetune_transformer(str(path), texts_v4, y_list, str(out), epochs, seed, lr)

    total_mb = sum(p.stat().st_size for p in DEPLOY_DIR.rglob("*") if p.is_file()) / 1024 / 1024
    print(f"[deploy] done in {time.time()-start:.0f}s, artifacts={total_mb:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
