import csv
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding


ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "experiments" / "slm26-common"))

from gpu_seqcls_runner import (  # noqa: E402
    ALL_ACTIONS,
    EncodedDataset,
    SeqClsConfig,
    amp_dtype,
    build_text,
    class_weights,
    compute_loss,
    make_schedule,
    require_cuda,
    seed_everything,
)


DATA_DIR = ROOT / "data"
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"


def parse_session_step(sample_id: str):
    match = re.match(r"(.+)-step_(\d+)$", sample_id)
    if not match:
        return sample_id, -1
    return match.group(1), int(match.group(2))


def assistant_actions(sample: Dict) -> List[str]:
    return [
        item.get("name", "")
        for item in (sample.get("history", []) or [])
        if item.get("role") == "assistant_action"
    ]


def load_rows(cfg: SeqClsConfig):
    with (DATA_DIR / "train_labels.csv").open(newline="", encoding="utf-8") as f:
        label_map = {row["id"]: row["action"] for row in csv.DictReader(f)}
    label_to_id = {label: idx for idx, label in enumerate(ALL_ACTIONS)}
    ids, samples, texts, labels = [], [], [], []
    with (DATA_DIR / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            sample = json.loads(line)
            sample_id = str(sample.get("id", ""))
            action = label_map.get(sample_id)
            if action is None:
                continue
            ids.append(sample_id)
            samples.append(sample)
            texts.append(build_text(sample, cfg.text_mode))
            labels.append(label_to_id[action])
    return ids, samples, texts, np.asarray(labels, dtype=np.int64)


def build_future_action_map(ids, samples):
    future_action = {}
    for sample_id, sample in zip(ids, samples):
        session_id, step = parse_session_step(sample_id)
        actions = assistant_actions(sample)
        if step > 0 and actions:
            future_action[(session_id, step - 1)] = actions[-1]
    return future_action


@torch.no_grad()
def predict_terminal(model, loader, device, cfg):
    model.eval()
    preds, golds = [], []
    dtype = amp_dtype(cfg.amp_dtype)
    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = model(**batch).logits
        preds.extend(torch.argmax(logits, dim=-1).detach().cpu().tolist())
        golds.extend(labels.detach().cpu().tolist())
    return np.asarray(golds, dtype=np.int64), np.asarray(preds, dtype=np.int64)


def combined_val_metrics(ids, labels, val_idx, terminal_val_idx, future_action, terminal_pred_int):
    pred_by_idx = {int(i): ALL_ACTIONS[int(p)] for i, p in zip(terminal_val_idx, terminal_pred_int)}
    true_names, pred_names = [], []
    for i in val_idx:
        true_names.append(ALL_ACTIONS[int(labels[i])])
        pred = pred_by_idx.get(int(i))
        if pred is None:
            pred = future_action.get(parse_session_step(ids[int(i)]))
        pred_names.append(pred)
    report = classification_report(
        true_names,
        pred_names,
        labels=ALL_ACTIONS,
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": float(f1_score(true_names, pred_names, average="macro", zero_division=0)),
        "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
    }


def run():
    cfg = SeqClsConfig(
        experiment_id="slm26-025",
        description="Terminal-only DeBERTa-v3-small focal-loss fine-tune.",
        model_path="hf_models/microsoft__deberta-v3-small",
        text_mode="rich_v2",
        max_length=256,
        epochs=5,
        batch_size=96,
        grad_accum_steps=1,
        learning_rate=4e-5,
        weight_decay=0.01,
        warmup_ratio=0.08,
        loss="focal",
        focal_gamma=1.5,
        class_weight_power=1.0,
        seed=42,
        amp_dtype="fp16",
        max_train_seconds=1500,
    )
    start = time.time()
    seed_everything(cfg.seed)
    device = require_cuda()
    model_path = ROOT / cfg.model_path
    print(f"[{cfg.experiment_id}] device={torch.cuda.get_device_name(0)}", flush=True)

    ids, samples, texts, labels = load_rows(cfg)
    future_action = build_future_action_map(ids, samples)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=cfg.seed)
    base_train_idx, base_val_idx = next(skf.split(np.zeros(len(labels)), labels))
    terminal_train_idx = np.asarray(
        [i for i in base_train_idx if parse_session_step(ids[int(i)]) not in future_action], dtype=np.int64
    )
    terminal_val_idx = np.asarray(
        [i for i in base_val_idx if parse_session_step(ids[int(i)]) not in future_action], dtype=np.int64
    )

    train_texts = [texts[int(i)] for i in terminal_train_idx]
    val_texts = [texts[int(i)] for i in terminal_val_idx]
    train_labels = [int(labels[int(i)]) for i in terminal_train_idx]
    val_labels = [int(labels[int(i)]) for i in terminal_val_idx]

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    print(
        f"[{cfg.experiment_id}] tokenizing terminal_train={len(train_labels)} terminal_val={len(val_labels)}",
        flush=True,
    )
    train_enc = tokenizer(train_texts, max_length=cfg.max_length, truncation=True, padding=False)
    val_enc = tokenizer(val_texts, max_length=cfg.max_length, truncation=True, padding=False)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8)
    train_loader = DataLoader(
        EncodedDataset(train_enc, train_labels),
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collator,
        pin_memory=True,
    )
    val_loader = DataLoader(
        EncodedDataset(val_enc, val_labels),
        batch_size=cfg.batch_size * 2,
        shuffle=False,
        collate_fn=collator,
        pin_memory=True,
    )

    id_to_label = {idx: label for idx, label in enumerate(ALL_ACTIONS)}
    label_to_id = {label: idx for idx, label in id_to_label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=len(ALL_ACTIONS),
        id2label=id_to_label,
        label2id=label_to_id,
        local_files_only=True,
    )
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)

    weights = class_weights(train_labels, device, cfg.class_weight_power)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum_steps)
    total_steps = max(1, steps_per_epoch * cfg.epochs)
    scheduler = make_schedule(optimizer, total_steps, int(total_steps * cfg.warmup_ratio))
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp_dtype == "fp16"))
    dtype = amp_dtype(cfg.amp_dtype)

    history = []
    best = {"epoch": None, "terminal_macro_f1": -1.0, "combined_macro_f1": -1.0}
    global_step = 0
    time_limited = False
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            labels_tensor = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=dtype):
                logits = model(**batch).logits
                loss = compute_loss(logits, labels_tensor, weights, cfg)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running_loss += float(loss.detach().cpu())
            global_step += 1
            if time.time() - start > cfg.max_train_seconds:
                time_limited = True
                break

        golds, preds = predict_terminal(model, val_loader, device, cfg)
        terminal_macro = float(f1_score(golds, preds, average="macro", zero_division=0))
        combined = combined_val_metrics(ids, labels, base_val_idx, terminal_val_idx, future_action, preds)
        report = classification_report(
            golds,
            preds,
            labels=list(range(len(ALL_ACTIONS))),
            target_names=ALL_ACTIONS,
            output_dict=True,
            zero_division=0,
        )
        row = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, step),
            "terminal_macro_f1": terminal_macro,
            "combined_macro_f1": combined["macro_f1"],
            "terminal_per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
            "combined_per_class_f1": combined["per_class_f1"],
            "elapsed_sec": round(time.time() - start, 2),
            "global_step": global_step,
        }
        history.append(row)
        if row["combined_macro_f1"] > best["combined_macro_f1"]:
            best = {
                "epoch": epoch,
                "terminal_macro_f1": terminal_macro,
                "combined_macro_f1": combined["macro_f1"],
            }
        print(
            f"[{cfg.experiment_id}] epoch={epoch} loss={row['train_loss']:.4f} "
            f"terminal={terminal_macro:.4f} combined={combined['macro_f1']:.4f} "
            f"elapsed={row['elapsed_sec']}s",
            flush=True,
        )
        if time_limited:
            break

    result = {
        "experiment_id": cfg.experiment_id,
        "description": cfg.description,
        "model_path": str(model_path),
        "model_local_size_mb": round(sum(p.stat().st_size for p in model_path.rglob("*") if p.is_file()) / 1024 / 1024, 1),
        "terminal_train_samples": len(train_labels),
        "terminal_val_samples": len(val_labels),
        "val_samples": int(len(base_val_idx)),
        "epochs_configured": cfg.epochs,
        "batch_size": cfg.batch_size,
        "learning_rate": cfg.learning_rate,
        "loss": cfg.loss,
        "time_limited": time_limited,
        "best": best,
        "history": history,
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[{cfg.experiment_id}] saved {METRICS_PATH}", flush=True)


if __name__ == "__main__":
    run()
