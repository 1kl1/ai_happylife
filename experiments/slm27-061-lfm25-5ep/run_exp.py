"""LFM2.5-1.2B sLLM probe: custom seq-cls head (last-token pool) + LoRA(all-linear) + KD.

Guards: 1 epoch only, hard cap 5400s, thrash detector (abort if the first 500 steps
take >900s — the WDDM spill signature that killed the Qwen3-1.7B probe).
Gate: needs ~0.75+ to keep the sLLM track alive on this hardware.
"""
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
sys.path.append(str(ROOT / "experiments" / "slm26-common"))
from gpu_seqcls_runner import build_text as gpu_build_text  # noqa: E402
from gpu_seqcls_runner import class_weights, seed_everything  # noqa: E402

BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"
spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
ALL_ACTIONS = base.ALL_ACTIONS

MODEL_DIR = ROOT / "hf_models" / "LiquidAI__LFM2.5-1.2B-Instruct"
ALPHA = 0.7
KD_TEMP = 2.0
EPOCHS = 5
BATCH = 8
GRAD_ACCUM = 8
MAXLEN = 512
LR = 2e-4
MAX_TRAIN_SECONDS = 10500
THRASH_STEPS = 500
THRASH_SECONDS = 900


class Lfm2Classifier(nn.Module):
    def __init__(self, backbone, hidden, n_classes, pad_token_id):
        super().__init__()
        self.backbone = backbone
        self.score = nn.Linear(hidden, n_classes, bias=False)
        self.pad_token_id = pad_token_id

    def forward(self, input_ids=None, attention_mask=None):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        # last non-pad token per row
        seq_len = attention_mask.sum(dim=1) - 1
        pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), seq_len]
        return self.score(pooled.to(self.score.weight.dtype))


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


def gen1_teacher(n, dim):
    soft = np.zeros((n, dim), dtype=np.float32)
    sources = {0: (ROOT / "experiments" / "slm27-048-distill-large-len448", "val_probs.npy", "val_idx.npy")}
    for fold in range(1, 5):
        d = ROOT / "experiments" / "slm27-051-oof-students"
        sources[fold] = (d, f"val_probs_fold{fold + 1}.npy", f"val_idx_fold{fold + 1}.npy")
    for fold, (d, pn, ixn) in sources.items():
        soft[np.load(d / ixn)] = normalize_rows(np.load(d / pn))
    return soft


def main():
    start = time.time()
    seed_everything(42)
    device = torch.device("cuda:0")
    ids, samples, labels = base.load_data()
    label_to_id = {a: i for i, a in enumerate(ALL_ACTIONS)}
    y = np.asarray([label_to_id[l] for l in labels], dtype=np.int64)
    texts = [gpu_build_text(s, "rich_v5") for s in samples]
    soft_all = gen1_teacher(len(y), len(ALL_ACTIONS))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(np.zeros(len(y)), y))
    _, val1_idx = splits[0]
    val1_mask = np.zeros(len(y), dtype=bool)
    val1_mask[val1_idx] = True
    train_idx = np.where(~val1_mask)[0]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_enc = tokenizer([texts[i] for i in train_idx], max_length=MAXLEN, truncation=True, padding=False)
    val_enc = tokenizer([texts[i] for i in val1_idx], max_length=MAXLEN, truncation=True, padding=False)
    lens = [len(x) for x in train_enc["input_ids"][:4000]]
    print(f"[lfm] token len median={int(np.median(lens))} p90={int(np.percentile(lens, 90))} truncated@{MAXLEN}={np.mean([l >= MAXLEN for l in lens]):.2%}", flush=True)

    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)

    def collate(items):
        soft = torch.tensor(np.stack([b.pop("soft") for b in items]), dtype=torch.float32)
        out = collator(items)
        out["soft"] = soft
        return out

    train_hard = [int(y[i]) for i in train_idx]
    loader = DataLoader(DistillDataset(train_enc, train_hard, soft_all[train_idx]),
                        batch_size=BATCH, shuffle=True, collate_fn=collate, pin_memory=True)
    val_loader = DataLoader(
        DistillDataset(val_enc, [int(y[i]) for i in val1_idx], np.zeros((len(val1_idx), len(ALL_ACTIONS)), dtype=np.float32)),
        batch_size=BATCH * 4, shuffle=False, collate_fn=collate, pin_memory=True)

    backbone = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True, dtype=torch.bfloat16)
    hidden_size = backbone.config.hidden_size
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules="all-linear", task_type="FEATURE_EXTRACTION")
    backbone = get_peft_model(backbone, lora)
    backbone.print_trainable_parameters()
    model = Lfm2Classifier(backbone, hidden_size, len(ALL_ACTIONS), tokenizer.pad_token_id)
    model.score = model.score.to(torch.float32)
    model.to(device)

    cls_weights = class_weights(train_hard, device, 0.5)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=LR, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(loader) / GRAD_ACCUM)
    total_steps = max(1, steps_per_epoch * EPOCHS)
    warmup = int(total_steps * 0.06)

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def evaluate():
        model.eval()
        preds, probs_list = [], []
        with torch.no_grad():
            for vb in val_loader:
                vb.pop("soft")
                vb.pop("labels")
                vb = {k: v.to(device) for k, v in vb.items()}
                logits = model(**vb).float()
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                probs_list.append(probs)
                preds.extend(np.argmax(probs, axis=1).tolist())
        model.train()
        macro = float(f1_score(y[val1_idx], preds, average="macro", zero_division=0))
        return macro, np.concatenate(probs_list, axis=0)

    history = []
    aborted = None
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        running = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(loader, start=1):
            soft = batch.pop("soft").to(device)
            hard_t = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).float()
            log_student = F.log_softmax(logits / KD_TEMP, dim=-1)
            soft_t = torch.pow(soft.clamp_min(1e-9), 1.0 / KD_TEMP)
            soft_t = soft_t / soft_t.sum(dim=-1, keepdim=True)
            kd = F.kl_div(log_student, soft_t, reduction="batchmean") * (KD_TEMP ** 2)
            ce = F.cross_entropy(logits, hard_t, reduction="none")
            pt = torch.exp(-ce)
            focal = (cls_weights[hard_t] * ((1.0 - pt) ** 1.5) * ce).mean()
            loss = (ALPHA * kd + (1.0 - ALPHA) * focal) / GRAD_ACCUM
            loss.backward()
            running += float(loss.detach().cpu()) * GRAD_ACCUM
            if step % GRAD_ACCUM == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if step % 500 == 0:
                elapsed_ep = time.time() - t0
                print(f"[lfm]   ep{epoch} step {step}/{len(loader)} loss={running / step:.4f} ({elapsed_ep:.0f}s) vram={torch.cuda.memory_reserved() / 1e9:.1f}GB", flush=True)
                if step == THRASH_STEPS and elapsed_ep > THRASH_SECONDS:
                    aborted = f"thrash detected: {THRASH_STEPS} steps took {elapsed_ep:.0f}s > {THRASH_SECONDS}s"
                    print(f"[lfm] ABORT — {aborted}", flush=True)
                    break
            if time.time() - start > MAX_TRAIN_SECONDS:
                aborted = "time cap"
                print("[lfm] time cap reached", flush=True)
                break
        if aborted:
            break
        macro, probs = evaluate()
        history.append({"epoch": epoch, "loss": running / max(1, step), "macro_f1": macro,
                        "elapsed_sec": round(time.time() - start, 1)})
        print(f"[lfm] epoch {epoch}/{EPOCHS} loss={history[-1]['loss']:.4f} macro={macro:.4f}", flush=True)
        np.save(OUT_DIR / "val_probs.npy", probs)
        np.save(OUT_DIR / "val_idx.npy", val1_idx)

    result = {
        "experiment_id": "slm27-061",
        "description": "LFM2.5-1.2B custom seq-cls head + LoRA + KD probe (rich_v5, len512).",
        "history": history,
        "aborted": aborted,
        "elapsed_sec": round(time.time() - start, 2),
    }
    METRICS_PATH.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"history": history, "aborted": aborted}, indent=2), flush=True)


if __name__ == "__main__":
    main()
