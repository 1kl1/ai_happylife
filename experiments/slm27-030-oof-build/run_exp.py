"""Build OOF probability caches for folds 3-5 (indices 2,3,4) of the deploy_5 members.

Members per fold: xgb_gpu, ridge_lean_v2, linear_svc_full_v2 (classical) + klue_v4, deberta_v4 (GPU).
Folds 1-2 already exist from slm27-010/012/015/017/018/023/025.
"""
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import xgboost as xgb
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "experiments" / "slm27-common" / "prob_cache"
sys.path.append(str(ROOT / "experiments" / "slm26-common"))
from gpu_seqcls_runner import build_text as gpu_build_text  # noqa: E402
from gpu_seqcls_runner import class_weights, seed_everything  # noqa: E402

BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"
V2_PATH = ROOT / "experiments" / "slm27-012-korean-cross-features" / "run_exp.py"
spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
spec2 = importlib.util.spec_from_file_location("slm27_v2", V2_PATH)
v2 = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(v2)

ALL_ACTIONS = base.ALL_ACTIONS
FOLDS_TO_BUILD = (2, 3, 4)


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


def softmax_np(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def finetune_and_predict(model_path, train_texts, train_labels, val_texts, epochs, seed, lr,
                          batch_size=96, max_length=288):
    device = torch.device("cuda:0")
    seed_everything(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    train_enc = tokenizer(train_texts, max_length=max_length, truncation=True, padding=False)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    loader = DataLoader(TextDataset(train_enc, train_labels), batch_size=batch_size, shuffle=True,
                        collate_fn=collator, pin_memory=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=len(ALL_ACTIONS), local_files_only=True,
        id2label={i: a for i, a in enumerate(ALL_ACTIONS)}, label2id={a: i for i, a in enumerate(ALL_ACTIONS)},
    )
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)
    weights = class_weights(train_labels, device, 0.5)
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
    for epoch in range(1, epochs + 1):
        t0 = time.time()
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
        print(f"    epoch {epoch}/{epochs} ({time.time()-t0:.0f}s)", flush=True)

    model.eval()
    val_enc = tokenizer(val_texts, max_length=max_length, truncation=True, padding=False)
    val_loader = DataLoader(TextDataset(val_enc, [0] * len(val_texts)), batch_size=batch_size * 2,
                            shuffle=False, collate_fn=collator, pin_memory=True)
    probs = []
    with torch.no_grad():
        for batch in val_loader:
            batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**batch).logits
            probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.concatenate(probs, axis=0).astype(np.float32)


def main():
    start = time.time()
    ids, samples, labels = base.load_data()
    label_to_id = {a: i for i, a in enumerate(ALL_ACTIONS)}
    y = np.asarray([label_to_id[l] for l in labels], dtype=np.int64)

    texts_current = [base.build_text(s, "current") for s in samples]
    texts_rich = [base.build_text(s, "rich") for s in samples]
    texts_v4 = [gpu_build_text(s, "rich_v4") for s in samples]
    dicts = [base.dict_features(s, sid, t) for s, sid, t in zip(samples, ids, texts_rich)]
    cross = [v2.prompt_cross_features(s, sid) for s, sid in zip(samples, ids)]
    merged = [{**d, **c} for d, c in zip(dicts, cross)]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(len(y)), y))

    for fold in FOLDS_TO_BUILD:
        cache_path = CACHE_DIR / f"fold{fold + 1}_scores.npz"
        if cache_path.exists():
            print(f"[oof] fold{fold + 1} cache exists; skipping", flush=True)
            continue
        train_idx, val_idx = splits[fold]
        print(f"[oof] === fold {fold + 1}: train={len(train_idx)} val={len(val_idx)} ===", flush=True)

        prior_lookup = v2.build_bigram_prior(y, samples, train_idx, len(ALL_ACTIONS))
        prior_all = np.vstack([prior_lookup(s) for s in samples]).astype(np.float32)
        log_prior = np.log(np.maximum(prior_all, 1e-9))

        print("[oof] vectorizing...", flush=True)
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

        dict_vec_v1 = DictVectorizer()
        scaler_v1 = MaxAbsScaler()
        x_dict_v1 = scaler_v1.fit_transform(dict_vec_v1.fit_transform(dicts))
        xgb_word = TfidfVectorizer(max_features=20000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
        xgb_char = TfidfVectorizer(max_features=12000, min_df=5, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        xgb_curr = TfidfVectorizer(max_features=8000, min_df=3, ngram_range=(1, 2), sublinear_tf=True)
        x_xgb = hstack(
            [xgb_word.fit_transform(texts_rich), xgb_char.fit_transform(texts_rich),
             xgb_curr.fit_transform(texts_current), x_dict_v1],
            format="csr",
        )

        scores = {}
        print("[oof] xgb...", flush=True)
        counts = np.bincount(y[train_idx], minlength=len(ALL_ACTIONS)).astype(np.float64)
        class_w = (len(train_idx) / (len(ALL_ACTIONS) * np.maximum(counts, 1.0))) ** 0.75
        xgb_model = xgb.XGBClassifier(
            device="cuda", tree_method="hist", max_bin=128, n_estimators=550, learning_rate=0.08,
            max_depth=7, min_child_weight=4.0, colsample_bytree=0.5, subsample=0.85,
            reg_lambda=1.5, reg_alpha=0.2, objective="multi:softprob", num_class=len(ALL_ACTIONS),
            eval_metric="mlogloss", random_state=42, n_jobs=8,
        )
        xgb_model.fit(x_xgb[train_idx], y[train_idx], sample_weight=class_w[y[train_idx]])
        scores["xgb_gpu"] = xgb_model.predict_proba(x_xgb[val_idx]).astype(np.float32)

        print("[oof] ridge_lean_v2 / linear_svc_full_v2 / ridge_lean...", flush=True)
        ridge = RidgeClassifier(alpha=1.2, class_weight="balanced")
        ridge.fit(x_lean_v2[train_idx], y[train_idx])
        scores["ridge_lean_v2"] = softmax_np(ridge.decision_function(x_lean_v2[val_idx]))
        svc = LinearSVC(C=0.72, class_weight="balanced", random_state=42, dual="auto", max_iter=4000)
        svc.fit(x_full_v2[train_idx], y[train_idx])
        scores["linear_svc_full_v2"] = softmax_np(svc.decision_function(x_full_v2[val_idx]))
        x_lean_v1 = hstack([x_rich_word, x_dict_v1], format="csr")
        ridge1 = RidgeClassifier(alpha=1.2, class_weight="balanced")
        ridge1.fit(x_lean_v1[train_idx], y[train_idx])
        scores["ridge_lean"] = softmax_np(ridge1.decision_function(x_lean_v1[val_idx]))

        print("[oof] klue_v4...", flush=True)
        train_texts = [texts_v4[i] for i in train_idx]
        val_texts = [texts_v4[i] for i in val_idx]
        train_labels = [int(y[i]) for i in train_idx]
        scores["klue_v4"] = finetune_and_predict(
            str(ROOT / "hf_models" / "klue__roberta-base"), train_texts, train_labels, val_texts,
            epochs=6, seed=42, lr=3e-5,
        )
        macro = f1_score(y[val_idx], np.argmax(scores["klue_v4"], axis=1), average="macro", zero_division=0)
        print(f"[oof] klue fold{fold + 1} macro={macro:.4f}", flush=True)

        print("[oof] deberta_v4...", flush=True)
        scores["deberta_v4"] = finetune_and_predict(
            str(ROOT / "hf_models" / "microsoft__deberta-v3-small"), train_texts, train_labels, val_texts,
            epochs=8, seed=42, lr=4e-5,
        )
        macro = f1_score(y[val_idx], np.argmax(scores["deberta_v4"], axis=1), average="macro", zero_division=0)
        print(f"[oof] deberta fold{fold + 1} macro={macro:.4f}", flush=True)

        np.savez_compressed(
            cache_path,
            val_idx=val_idx,
            y_val=y[val_idx],
            classes=np.asarray(ALL_ACTIONS),
            **{f"score_{name}": mat for name, mat in scores.items()},
        )
        print(f"[oof] saved {cache_path} elapsed={time.time()-start:.0f}s", flush=True)

    print(f"[oof] all done in {time.time()-start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
