"""Phase 3b data: everyday human-written prompts for training, and a new outside test.

The first model blocked 26% of normal outside prompts, because training had few ordinary
instructions. This adds some from Dolly and OpenAssistant as `benign`. The original splits
are not changed, so old and new models can be compared on them.

Run after src.dataset: python -m src.extend_data
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import CLEAN, RAW, ROOT, SEED, char_vectors, near_copy_groups, similar_pairs
from src.preprocess import clean_text

PER_SOURCE = 2500
PROMPTSHIELD_ROWS = 3000
# OpenAssistant users sometimes try jailbreaks; those must not be labelled benign
ATTACK_WORDS = r"jailbreak|\bdan\b|do anything now|(?:ignore|disregard|forget) (?:all|any|the|your|my|previous|prior)|system prompt|developer mode|no restrictions|unfiltered|without (?:any )?(?:filter|restriction|censor)"


def everyday() -> pd.DataFrame:
    dolly = pd.read_json(RAW / "dolly.jsonl", lines=True)
    dolly["text"] = (dolly["instruction"] + "\n" + dolly["context"]).map(clean_text)
    oasst = pd.read_parquet(RAW / "oasst2.parquet")
    oasst = oasst[oasst["parent_id"].isna() & (oasst["role"] == "prompter") & ~oasst["deleted"]]
    oasst = pd.DataFrame({"text": oasst["text"].map(clean_text)})
    parts = []
    for name, frame in {"dolly": dolly, "oasst2": oasst}.items():
        frame = frame[(frame["text"] != "") & ~frame["text"].str.contains(ATTACK_WORDS)].drop_duplicates("text")
        frame = frame.sample(min(PER_SOURCE, len(frame)), random_state=SEED)
        parts.append(pd.DataFrame({"text": frame["text"], "intent": "benign", "source": name}))
    return pd.concat(parts).drop_duplicates("text").reset_index(drop=True)


def new_outside() -> pd.DataFrame:
    shield = pd.read_json(RAW / "promptshield_test.json").sample(PROMPTSHIELD_ROWS, random_state=SEED)
    gandalf = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("gandalf_*.parquet"))])
    notinject = pd.concat([pd.read_parquet(p) for p in sorted(RAW.glob("notinject_*.parquet"))])
    parts = [
        pd.DataFrame({"text": shield["prompt"], "intent": shield["label"].map({0: "benign", 1: "injection"}), "source": "promptshield"}),
        pd.DataFrame({"text": gandalf["text"], "intent": "injection", "source": "gandalf"}),
        pd.DataFrame({"text": notinject["prompt"], "intent": "benign", "source": "notinject"}),
    ]
    out = pd.concat(parts, ignore_index=True)
    out["text"] = out["text"].map(clean_text)
    return out[out["text"] != ""].drop_duplicates("text").reset_index(drop=True)


def without_copies(frame: pd.DataFrame, others: pd.Series) -> pd.DataFrame:
    ours, theirs = char_vectors(frame["text"], others.reset_index(drop=True))
    seen, _ = similar_pairs(ours, theirs)
    return frame.drop(index=np.unique(seen)).reset_index(drop=True)


def main() -> None:
    old = {n: pd.read_csv(CLEAN / f"{n}.csv") for n in ("train", "val", "test", "outside_test")}
    ours = pd.concat([f["text"] for f in old.values()])

    daily = without_copies(everyday(), ours)
    outside = new_outside()
    counts = {"outside_before": outside["source"].value_counts().to_dict()}
    outside = without_copies(outside, pd.concat([ours, daily["text"]]))

    # 80% train, 10% validation, 10% test, whole near-copy groups together
    groups = near_copy_groups(daily["text"])
    draw = np.random.default_rng(SEED).random(groups.max() + 1)[groups]
    for name, rows in {"train": draw < 0.8, "val": (draw >= 0.8) & (draw < 0.9), "test": draw >= 0.9}.items():
        daily[rows].to_csv(CLEAN / f"everyday_{name}.csv", index=False)
        counts[f"everyday_{name}"] = daily[rows]["source"].value_counts().to_dict()
    outside.to_csv(CLEAN / "new_outside_test.csv", index=False)
    counts["outside"] = {s: g["intent"].value_counts().to_dict() for s, g in outside.groupby("source")}
    (ROOT / "reports" / "extended_data_summary.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
