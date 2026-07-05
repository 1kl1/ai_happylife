"""Distill the deploy_5 OOF ensemble into a single KLUE RoBERTa-base student.

Training rows: folds 2-5 (56k) with OOF soft labels from the blend (models never saw their own fold).
Eval: fold-1 val (14k) — the student never trains on it, so the comparison to members is honest.
Loss: alpha * KL(student || blend_soft^T) + (1-alpha) * focal CE(hard labels).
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
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
CACHE_DIR = ROOT / "experiments" / "slm27-common" / "prob_cache"
PRUNED_METRICS = ROOT / "experiments" / "slm27-024-pruned-blend" / "metrics.json"
sys.path.append(str(ROOT / "experiments" / "slm26-common"))
from gpu_seqcls_runner import build_text as gpu_build_text  # noqa: E402
from gpu_seqcls_runner import class_weights, seed_everything  # noqa: E402

BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"
spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

ALL_ACTIONS = base.ALL_ACTIONS
MEMBERS = ["klue_v4", "deberta_v4", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"]
FOLD_TRANSFORMER_DIRS = {
    0: {"klue_v4": "slm27-017-klue-rich-v4", "deberta_v4": "slm27-018-deberta-rich-v4"},
    1: {"klue_v4": "slm27-023-klue-v4-fold2", "deberta_v4": "slm27-025-deberta-v4-fold2"},
}
ALPHA = 0.7
KD_TEMP = 2.0
EPOCHS = 6
BATCH = 96
MAXLEN = 288
LR = 3e-5


class DistillDataset(Dataset):
    def __init__(self, encodings, hard, soft):
        self.encodings = encodings
        self.hard = hard
        self.soft = soft

    def __len__(self):
        return len(self.hard)

    def __getitem__(self, idx):
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = self.hard[idx]
        item["soft"] = self.soft[idx]
        return item


def normalize_rows(mat):
    mat = np.maximum(mat.astype(np.float64), 1e-9)
    return (mat / mat.sum(axis=1, keepdims=True)).astype(np.float32)


def load_fold_scores(fold):
    cache = np.load(CACHE_DIR / f"fold{fold + 1}_scores.npz", allow_pickle=True)
    val_idx = cache["val_idx"]
    scores = {
        key.removeprefix("score_"): normalize_rows(cache[key])
        for key in cache.files
        if key.startswith("score_")
    }
    if fold == 0:
        v2_path = CACHE_DIR / "fold1_scores_v2.npz"
        if v2_path.exists():
            v2_cache = np.load(v2_path, allow_pickle=True)
            if np.array_equal(v2_cache["val_idx"], val_idx):
                for key in v2_cache.files:
                    if key.startswith("score_"):
                        scores[key.removeprefix("score_")] = normalize_rows(v2_cache[key])
    for name, folder in FOLD_TRANSFORMER_DIRS.get(fold, {}).items():
        tdir = ROOT / "experiments" / folder
        if (tdir / "val_probs.npy").exists() and np.array_equal(np.load(tdir / "val_idx.npy"), val_idx):
            scores[name] = normalize_rows(np.load(tdir / "val_probs.npy"))
    missing = [m for m in MEMBERS if m not in scores]
    if missing:
        raise SystemExit(f"fold{fold + 1} missing members: {missing}")
    return val_idx, cache["y_val"], scores


def main():
    start = time.time()
    seed_everything(42)
    device = torch.device("cuda:0")
    ids, samples, labels = base.load_data()
    label_to_id = {a: i for i, a in enumerate(ALL_ACTIONS)}
    y = np.asarray([label_to_id[l] for l in labels], dtype=np.int64)
    texts_v4 = [gpu_build_text(s, "rich_v4") for s in samples]

    pruned = json.loads(PRUNED_METRICS.read_text(encoding="utf-8"))
    weights = {m: pruned["subsets"]["deploy_5"]["weights"][m] for m in MEMBERS}
    wsum = sum(weights.values())
    weights = {m: w / wsum for m, w in weights.items()}
    mult = np.asarray([pruned["subsets"]["deploy_5"]["multipliers"][a] for a in ALL_ACTIONS], dtype=np.float32)

    soft_all = np.zeros((len(y), len(ALL_ACTIONS)), dtype=np.float32)
    have = np.zeros(len(y), dtype=bool)
    blend_oof_macro = {}
    for fold in range(5):
        path = CACHE_DIR / f"fold{fold + 1}_scores.npz"
        if not path.exists():
            print(f"[distill] fold{fold + 1} cache missing; skipping", flush=True)
            continue
        val_idx, y_val, scores = load_fold_scores(fold)
        blend = sum(weights[m] * scores[m] for m in MEMBERS)
        blend = blend * mult[None, :]
        blend = blend / np.maximum(blend.sum(axis=1, keepdims=True), 1e-12)
        soft_all[val_idx] = blend
        have[val_idx] = True
        blend_oof_macro[f"fold{fold + 1}"] = float(
            f1_score(y_val, np.argmax(blend * mult, axis=1), average="macro", zero_division=0)
        )
    print(f"[distill] blend OOF macro per fold: {blend_oof_macro}", flush=True)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(len(y)), y))
    _, val1_idx = splits[0]
    val1_mask = np.zeros(len(y), dtype=bool)
    val1_mask[val1_idx] = True
    train_mask = have & ~val1_mask
    train_idx = np.where(train_mask)[0]
    print(f"[distill] student train rows={len(train_idx)} eval rows={len(val1_idx)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(ROOT / "hf_models" / "klue__roberta-base", local_files_only=True)
    train_texts = [texts_v4[i] for i in train_idx]
    train_enc = tokenizer(train_texts, max_length=MAXLEN, truncation=True, padding=False)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    def collate(batch):
        soft = torch.tensor(np.stack([b.pop("soft") for b in batch]), dtype=torch.float32)
        out = collator(batch)
        out["soft"] = soft
        return out

    train_hard = [int(y[i]) for i in train_idx]
    train_soft = soft_all[train_idx]
    loader = DataLoader(
        DistillDataset(train_enc, train_hard, train_soft),
        batch_size=BATCH, shuffle=True, collate_fn=collate, pin_memory=True,
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        ROOT / "hf_models" / "klue__roberta-base", num_labels=len(ALL_ACTIONS), local_files_only=True,
        id2label={i: a for i, a in enumerate(ALL_ACTIONS)}, label2id={a: i for i, a in enumerate(ALL_ACTIONS)},
    )
    model.to(device)
    cls_weights = class_weights(train_hard, device, 0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(loader)) * EPOCHS)
    warmup = int(total_steps * 0.06)

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    val_texts = [texts_v4[i] for i in val1_idx]
    val_enc = tokenizer(val_texts, max_length=MAXLEN, truncation=True, padding=False)
    val_loader = DataLoader(
        DistillDataset(val_enc, [int(y[i]) for i in val1_idx], np.zeros((len(val1_idx), len(ALL_ACTIONS)), dtype=np.float32)),
        batch_size=BATCH * 2, shuffle=False, collate_fn=collate, pin_memory=True,
    )

    def evaluate():
        model.eval()
        preds, probs_list = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch.pop("soft")
                batch.pop("labels")
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(**batch).logits
                probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
                probs_list.append(probs)
                preds.extend(np.argmax(probs, axis=1).tolist())
        model.train()
        macro = float(f1_score(y[val1_idx], preds, average="macro", zero_division=0))
        return macro, np.concatenate(probs_list, axis=0)

    history = []
    best = {"macro_f1": -1.0}
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        running = 0.0
        for batch in loader:
            soft = batch.pop("soft").to(device)
            hard = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**batch).logits
                log_student = F.log_softmax(logits / KD_TEMP, dim=-1)
                soft_t = torch.pow(soft.clamp_min(1e-9), 1.0 / KD_TEMP)
                soft_t = soft_t / soft_t.sum(dim=-1, keepdim=True)
                kd = F.kl_div(log_student, soft_t, reduction="batchmean") * (KD_TEMP ** 2)
                ce = F.cross_entropy(logits, hard, reduction="none")
                pt = torch.exp(-ce)
                focal = (cls_weights[hard] * ((1.0 - pt) ** 1.5) * ce).mean()
                loss = ALPHA * kd + (1.0 - ALPHA) * focal
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += float(loss.detach().cpu())
        macro, probs = evaluate()
        history.append({"epoch": epoch, "loss": running / max(1, len(loader)), "macro_f1": macro,
                        "elapsed_sec": round(time.time() - start, 1)})
        print(f"[distill] epoch {epoch}/{EPOCHS} loss={history[-1]['loss']:.4f} macro={macro:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if macro > best["macro_f1"]:
            best = {"macro_f1": macro, "epoch": epoch}
            np.save(OUT_DIR / "val_probs.npy", probs)
            np.save(OUT_DIR / "val_idx.npy", val1_idx)
            for attempt in range(4):
                try:
                    model.half().save_pretrained(OUT_DIR / "student", safe_serialization=True)
                    model.float()
                    tokenizer.save_pretrained(OUT_DIR / "student")
                    break
                except Exception as exc:  # Windows AV/file-lock race (os error 1224)
                    model.float()
                    print(f"[distill] save retry {attempt + 1}: {exc}", flush=True)
                    time.sleep(5)

    result = {
        "experiment_id": "slm27-047",
        "description": "KLUE-base student distilled from deploy_5 OOF blend (folds 2-5 train, fold-1 eval).",
        "blend_oof_macro": blend_oof_macro,
        "history": history,
        "best": best,
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best": best}, indent=2), flush=True)


if __name__ == "__main__":
    main()
