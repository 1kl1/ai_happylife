"""Train the deploy-v2 students on the FULL 70k train set.

Members (recipe.json):
- gen2_l448: klue-large, len448, gen-1 student OOF soft labels, schedule 8ep / stop at 7 (peak epoch in slm27-052)
- student_base_12ep: klue-base, len288, round-1 deploy_5 blend OOF soft labels, schedule 12ep / stop at 8 (peak in slm27-045)

Saved fp16 to model/deploy2/. All soft labels are OOF-clean for every row.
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
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
DEPLOY_DIR = ROOT / "model" / "deploy2"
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

ALPHA = 0.7
KD_TEMP = 2.0
MEMBERS = ["klue_v4", "deberta_v4", "xgb_gpu", "ridge_lean_v2", "linear_svc_full_v2"]
FOLD_TRANSFORMER_DIRS = {
    0: {"klue_v4": "slm27-017-klue-rich-v4", "deberta_v4": "slm27-018-deberta-rich-v4"},
    1: {"klue_v4": "slm27-023-klue-v4-fold2", "deberta_v4": "slm27-025-deberta-v4-fold2"},
}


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
        v2 = np.load(CACHE_DIR / "fold1_scores_v2.npz", allow_pickle=True)
        if np.array_equal(v2["val_idx"], val_idx):
            for key in v2.files:
                if key.startswith("score_"):
                    scores[key.removeprefix("score_")] = normalize_rows(v2[key])
    for name, folder in FOLD_TRANSFORMER_DIRS.get(fold, {}).items():
        tdir = ROOT / "experiments" / folder
        if (tdir / "val_probs.npy").exists() and np.array_equal(np.load(tdir / "val_idx.npy"), val_idx):
            scores[name] = normalize_rows(np.load(tdir / "val_probs.npy"))
    missing = [m for m in MEMBERS if m not in scores]
    if missing:
        raise SystemExit(f"fold{fold + 1} missing members: {missing}")
    return val_idx, cache["y_val"], scores


def round1_teacher(y):
    pruned = json.loads(PRUNED_METRICS.read_text(encoding="utf-8"))
    weights = {m: pruned["subsets"]["deploy_5"]["weights"][m] for m in MEMBERS}
    wsum = sum(weights.values())
    weights = {m: w / wsum for m, w in weights.items()}
    soft = np.zeros((len(y), len(ALL_ACTIONS)), dtype=np.float32)
    for fold in range(5):
        val_idx, _, scores = load_fold_scores(fold)
        soft[val_idx] = sum(weights[m] * scores[m] for m in MEMBERS)
    return soft


def gen1_teacher(y):
    soft = np.zeros((len(y), len(ALL_ACTIONS)), dtype=np.float32)
    sources = {0: (ROOT / "experiments" / "slm27-048-distill-large-len448", "val_probs.npy", "val_idx.npy")}
    for fold in range(1, 5):
        d = ROOT / "experiments" / "slm27-051-oof-students"
        sources[fold] = (d, f"val_probs_fold{fold + 1}.npy", f"val_idx_fold{fold + 1}.npy")
    for fold, (d, pn, ixn) in sources.items():
        probs = normalize_rows(np.load(d / pn))
        soft[np.load(d / ixn)] = probs
    return soft


def train_student(tag, model_dir, soft_all, y, texts, maxlen, batch, lr, sched_epochs, stop_epoch, seed):
    device = torch.device("cuda:0")
    seed_everything(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    enc = tokenizer(texts, max_length=maxlen, truncation=True, padding=False)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    def collate(batch_items):
        soft = torch.tensor(np.stack([b.pop("soft") for b in batch_items]), dtype=torch.float32)
        out = collator(batch_items)
        out["soft"] = soft
        return out

    hard = [int(v) for v in y]
    loader = DataLoader(DistillDataset(enc, hard, soft_all), batch_size=batch, shuffle=True,
                        collate_fn=collate, pin_memory=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, num_labels=len(ALL_ACTIONS), local_files_only=True,
        id2label={i: a for i, a in enumerate(ALL_ACTIONS)}, label2id={a: i for i, a in enumerate(ALL_ACTIONS)},
    )
    model.to(device)
    cls_weights = class_weights(hard, device, 0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, math.ceil(len(loader)) * sched_epochs)
    warmup = int(total_steps * 0.06)

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")
    start = time.time()
    for epoch in range(1, stop_epoch + 1):
        t0 = time.time()
        running = 0.0
        model.train()
        for batch_items in loader:
            soft = batch_items.pop("soft").to(device)
            hard_t = batch_items.pop("labels").to(device)
            batch_items = {k: v.to(device) for k, v in batch_items.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(**batch_items).logits
                log_student = F.log_softmax(logits / KD_TEMP, dim=-1)
                soft_t = torch.pow(soft.clamp_min(1e-9), 1.0 / KD_TEMP)
                soft_t = soft_t / soft_t.sum(dim=-1, keepdim=True)
                kd = F.kl_div(log_student, soft_t, reduction="batchmean") * (KD_TEMP ** 2)
                ce = F.cross_entropy(logits, hard_t, reduction="none")
                pt = torch.exp(-ce)
                focal = (cls_weights[hard_t] * ((1.0 - pt) ** 1.5) * ce).mean()
                loss = ALPHA * kd + (1.0 - ALPHA) * focal
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running += float(loss.detach().cpu())
        print(f"[{tag}] epoch {epoch}/{stop_epoch} (sched {sched_epochs}) loss={running / max(1, len(loader)):.4f} ({time.time() - t0:.0f}s)", flush=True)

    out = DEPLOY_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            model.half().save_pretrained(out, safe_serialization=True)
            tokenizer.save_pretrained(out)
            break
        except Exception as exc:
            model.float()
            print(f"[{tag}] save retry {attempt + 1}: {exc}", flush=True)
            time.sleep(5)
    print(f"[{tag}] saved to {out} total={time.time() - start:.0f}s", flush=True)


def main():
    ids, samples, labels = base.load_data()
    label_to_id = {a: i for i, a in enumerate(ALL_ACTIONS)}
    y = np.asarray([label_to_id[l] for l in labels], dtype=np.int64)
    texts = [gpu_build_text(s, "rich_v4") for s in samples]

    soft_r1 = round1_teacher(y)
    soft_g1 = gen1_teacher(y)

    train_student("gen2_l448", ROOT / "hf_models" / "klue__roberta-large", soft_g1, y, texts,
                  maxlen=448, batch=24, lr=1.5e-5, sched_epochs=8, stop_epoch=7, seed=42)
    train_student("student_base_12ep", ROOT / "hf_models" / "klue__roberta-base", soft_r1, y, texts,
                  maxlen=288, batch=96, lr=3e-5, sched_epochs=12, stop_epoch=8, seed=42)


if __name__ == "__main__":
    main()
