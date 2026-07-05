import csv
import json
import os
import re
import runpy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
BASE = ROOT / "experiments" / "slm26-010-gpu-hash-embeddingbag" / "run_exp.py"
CACHE = ROOT / "experiments" / "slm26-010-gpu-hash-embeddingbag" / "hashed_features.npz"

os.environ["HASH_OUT_DIR"] = str(OUT_DIR)
os.environ["HASH_CACHE_PATH"] = str(CACHE)
os.environ["HASH_EMBED_DIM"] = "160"
os.environ["HASH_HIDDEN_DIM"] = "640"
os.environ["HASH_DROPOUT"] = "0.40"
os.environ["HASH_EPOCHS"] = "14"
os.environ["HASH_LR"] = "0.0011"
os.environ["HASH_WEIGHT_POWER"] = "0.95"

BASE_NS = runpy.run_path(str(BASE))
ALL_ACTIONS = BASE_NS["ALL_ACTIONS"]
HashDataset = BASE_NS["HashDataset"]
HashBagClassifier = BASE_NS["HashBagClassifier"]
build_or_load_cache = BASE_NS["build_or_load_cache"]
class_weights = BASE_NS["class_weights"]
collate = BASE_NS["collate"]
normalize_meta = BASE_NS["normalize_meta"]
predict_probs = BASE_NS["predict_probs"]


def parse_session_step(sample_id: str):
    match = re.match(r"(.+)-step_(\d+)$", sample_id)
    if not match:
        return sample_id, -1
    return match.group(1), int(match.group(2))


def assistant_actions(sample):
    return [
        item.get("name", "")
        for item in (sample.get("history", []) or [])
        if item.get("role") == "assistant_action"
    ]


def load_ids_and_samples():
    with (DATA_DIR / "train_labels.csv").open(newline="", encoding="utf-8") as f:
        label_map = {row["id"]: row["action"] for row in csv.DictReader(f)}
    ids, samples = [], []
    with (DATA_DIR / "train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            sample = json.loads(line)
            sample_id = sample.get("id", "")
            if sample_id not in label_map:
                continue
            ids.append(sample_id)
            samples.append(sample)
    return ids, samples


def terminal_indices(ids, samples):
    future_action = {}
    for sample_id, sample in zip(ids, samples):
        session_id, step = parse_session_step(sample_id)
        actions = assistant_actions(sample)
        if step > 0 and actions:
            future_action[(session_id, step - 1)] = actions[-1]
    terminal = [i for i, sample_id in enumerate(ids) if parse_session_step(sample_id) not in future_action]
    return np.asarray(terminal, dtype=np.int64), future_action


def optimize_multipliers(probs, y_true):
    def loss(weights):
        pred = np.argmax(probs * np.asarray(weights), axis=1)
        return -f1_score(y_true, pred, average="macro", zero_division=0)

    res = minimize(loss, np.ones(probs.shape[1]), method="Powell", options={"maxiter": 80, "disp": False})
    weights = np.maximum(res.x, 1e-4)
    return weights / weights.mean()


def metrics(y_true, probs, tune):
    weights = np.ones(probs.shape[1])
    if tune:
        weights = optimize_multipliers(probs, y_true)
    pred = np.argmax(probs * weights, axis=1)
    report = classification_report(
        y_true,
        pred,
        labels=list(range(len(ALL_ACTIONS))),
        target_names=ALL_ACTIONS,
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "weights": [round(float(w), 4) for w in weights],
        "per_class_f1": {label: report[label]["f1-score"] for label in ALL_ACTIONS},
    }


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    start = time.time()
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    ids, samples = load_ids_and_samples()
    term_idx, _ = terminal_indices(ids, samples)
    feature_ids, offsets, meta, labels = build_or_load_cache()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(labels)), labels))
    term_set = set(map(int, term_idx))
    train_idx = np.asarray([i for i in train_idx if int(i) in term_set], dtype=np.int64)
    val_idx = np.asarray([i for i in val_idx if int(i) in term_set], dtype=np.int64)
    meta = normalize_meta(meta, train_idx).astype(np.float32)

    train_loader = DataLoader(
        HashDataset(feature_ids, offsets, meta, labels, train_idx),
        batch_size=512,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        HashDataset(feature_ids, offsets, meta, labels, val_idx),
        batch_size=1024,
        shuffle=False,
        collate_fn=collate,
        num_workers=0,
        pin_memory=True,
    )

    device = torch.device("cuda:0")
    model = HashBagClassifier(meta_dim=meta.shape[1]).to(device)
    weights = class_weights(labels, train_idx, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(os.environ["HASH_LR"]), weight_decay=1e-4)
    epochs = int(os.environ["HASH_EPOCHS"])
    total_steps = len(train_loader) * epochs
    warmup_steps = max(1, int(total_steps * 0.08))

    def lr_factor(step):
        if step < warmup_steps:
            return float(step + 1) / warmup_steps
        return max(0.05, float(total_steps - step) / max(1, total_steps - warmup_steps))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda")
    history = []
    best = {"epoch": None, "argmax": None, "tuned": None}
    global_step = 0

    print(
        f"[slm26-024] terminal_train={len(train_idx)} terminal_val={len(val_idx)} "
        f"device={torch.cuda.get_device_name(0)}",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for batch_ids, batch_offsets, batch_meta, batch_labels in train_loader:
            batch_ids = batch_ids.to(device, non_blocking=True)
            batch_offsets = batch_offsets.to(device, non_blocking=True)
            batch_meta = batch_meta.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(batch_ids, batch_offsets, batch_meta)
                loss = F.cross_entropy(logits, batch_labels, weight=weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += float(loss.detach().cpu())
            global_step += 1

        probs, golds = predict_probs(model, val_loader, device)
        argmax = metrics(golds, probs, tune=False)
        tuned = metrics(golds, probs, tune=True)
        row = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "argmax_terminal_macro_f1": argmax["macro_f1"],
            "tuned_terminal_macro_f1": tuned["macro_f1"],
            "elapsed_sec": round(time.time() - start, 2),
        }
        history.append(row)
        if best["tuned"] is None or tuned["macro_f1"] > best["tuned"]["macro_f1"]:
            best = {"epoch": epoch, "argmax": argmax, "tuned": tuned}
        print(
            f"[slm26-024] epoch={epoch} loss={row['train_loss']:.4f} "
            f"argmax={row['argmax_terminal_macro_f1']:.4f} tuned={row['tuned_terminal_macro_f1']:.4f} "
            f"elapsed={row['elapsed_sec']}s",
            flush=True,
        )

    result = {
        "experiment_id": "slm26-024",
        "description": "GPU EmbeddingBag classifier trained only on terminal rows as a terminal fallback candidate.",
        "terminal_train_samples": int(len(train_idx)),
        "terminal_val_samples": int(len(val_idx)),
        "epochs": epochs,
        "best": best,
        "history": history,
        "elapsed_sec": round(time.time() - start, 2),
    }
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"[slm26-024] saved {METRICS_PATH}", flush=True)


if __name__ == "__main__":
    run()
