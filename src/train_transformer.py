"""Fine-tune a transformer on the clean split, choosing the epoch on validation data.

Run: python -m src.train_transformer --epochs 3
     python -m src.train_transformer --max-steps 40      (speed check, saves nothing)
     python -m src.train_transformer --epochs 2 --everyday --name distilbert_v2      (Phase 3b)
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.metrics import measure

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
NAMES = {0: "benign", 1: "injection"}
SEED = 42


def batches(lengths: list[int], size: int, shuffle: bool) -> list[list[int]]:
    """Put texts of similar length together, so little time is spent on padding."""
    order = list(range(len(lengths)))
    if not shuffle:
        order.sort(key=lengths.__getitem__)
        return [order[i : i + size] for i in range(0, len(order), size)]
    random.shuffle(order)
    out = []
    for i in range(0, len(order), size * 50):
        pool = sorted(order[i : i + size * 50], key=lengths.__getitem__)
        out += [pool[j : j + size] for j in range(0, len(pool), size)]
    random.shuffle(out)
    return out


def predict(model, tok, texts, max_len: int, device: str, size: int = 64) -> np.ndarray:
    model.eval()
    ids = tok(list(texts), truncation=True, max_length=max_len)["input_ids"]
    score = np.zeros(len(ids))
    with torch.inference_mode():
        for batch in batches([len(x) for x in ids], size, shuffle=False):
            enc = tok.pad({"input_ids": [ids[i] for i in batch]}, return_tensors="pt").to(device)
            score[batch] = torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy()
    return score


def train(train_df, val_df, args, out: Path | None):
    random.seed(SEED), np.random.seed(SEED), torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label=NAMES, label2id={v: k for k, v in NAMES.items()}
    ).to(device)
    ids = tok(train_df["text"].tolist(), truncation=True, max_length=args.max_len)["input_ids"]
    y = torch.tensor((train_df["intent"] == "injection").astype(int).to_numpy())
    lengths = [len(x) for x in ids]

    per_epoch = -(-len(ids) // args.batch_size)
    total = args.max_steps or per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, total // 10, total)
    history, best, step, start = [], -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch in batches(lengths, args.batch_size, shuffle=True):
            enc = tok.pad({"input_ids": [ids[i] for i in batch]}, return_tensors="pt").to(device)
            loss = model(**enc, labels=y[batch].to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(), sched.step(), opt.zero_grad()
            step += 1
            if step % 100 == 0:
                print(f"step {step}/{total} loss {loss.item():.3f} {time.time() - start:.0f}s", flush=True)
            if args.max_steps and step >= args.max_steps:
                took = (time.time() - start) / step
                print(f"{took:.2f} s per step, about {took * per_epoch / 60:.0f} min per epoch on {device}")
                return model, tok, history
        if val_df is not None:
            score = predict(model, tok, val_df["text"], args.max_len, device)
            m = measure(val_df["intent"], score)
            history.append({"epoch": epoch, "minutes": round((time.time() - start) / 60, 1), **m})
            print(json.dumps(history[-1]), flush=True)
            if out and m["roc_auc"] > best:  # AUC does not depend on the threshold, which is chosen later
                best = m["roc_auc"]
                model.save_pretrained(out), tok.save_pretrained(out)
                np.save(out / "val_score.npy", score)
    return model, tok, history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="distilbert/distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=192)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--name", default="distilbert")
    parser.add_argument("--everyday", action="store_true", help="add the everyday prompts from src.extend_data")
    args = parser.parse_args()

    out = ROOT / "models" / args.name
    prefixes = ("", "everyday_") if args.everyday else ("",)
    train_df, val_df = (pd.concat([pd.read_csv(CLEAN / f"{p}{n}.csv") for p in prefixes], ignore_index=True) for n in ("train", "val"))
    print(f"train {len(train_df)} rows, validation {len(val_df)} rows", flush=True)
    _, _, history = train(train_df, val_df, args, out)
    if history:
        report = {"settings": vars(args), "validation": history}
        (ROOT / "reports" / f"{args.name}_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
