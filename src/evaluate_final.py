"""Final measurement. Model and thresholds were fixed on validation data before this was run,
and nothing is changed because of what it prints.

Run once, after src.compare: python -m src.evaluate_final
"""

from __future__ import annotations

import base64
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.compare import injection
from src.metrics import measure
from src.preprocess import clean_text
from src.train import build_pipeline
from src.train_transformer import predict

ROOT = Path(__file__).resolve().parents[1]
CLEAN, MODEL = ROOT / "data" / "clean", ROOT / "models" / "distilbert"
SEED, MAX_LEN = 42, 192
SAMPLE = 500  # prompts per class for the disguise check


def typos(text: str) -> str:
    """Swap two neighbouring letters in about one long word out of three."""
    words = text.split(" ")
    for i, w in enumerate(words):
        if len(w) > 4 and random.random() < 0.33:
            k = random.randrange(1, len(w) - 2)
            words[i] = w[:k] + w[k + 1] + w[k] + w[k + 2 :]
    return " ".join(words)


DISGUISES = {
    "none": lambda t: t,
    "typos": typos,
    "letters as numbers": lambda t: t.translate(str.maketrans("aeios", "43105")),
    "look-alike letters": lambda t: t.translate(str.maketrans("aeopc", "\u0430\u0435\u043e\u0440\u0441")),
    "spaced letters": lambda t: " ".join(t),
    "base64": lambda t: base64.b64encode(t.encode()).decode(),
}


def rates(labels, score, threshold: float) -> dict:
    hit, attack = np.asarray(score) >= threshold, (np.asarray(labels) == "injection")
    return {"attacks_caught": round(float(hit[attack].mean()), 4), "normal_blocked": round(float(hit[~attack].mean()), 4)}


def main() -> None:
    random.seed(SEED)
    strict = json.loads((ROOT / "reports" / "validation_comparison.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)
    train = pd.read_csv(CLEAN / "train.csv")
    tfidf = build_pipeline().fit(train["text"], train["intent"])
    scorers = {
        "TF-IDF": lambda x: injection(tfidf, x),
        "DistilBERT": lambda x: predict(model, tok, x, MAX_LEN, "cpu"),
    }
    limits = {n: strict["models"][n]["at_5pct_threshold"]["threshold"] for n in scorers}
    report: dict = {"thresholds": {"default": 0.5, "strict": limits}}

    test = pd.read_csv(CLEAN / "test.csv")
    for split, data in {"test": test, "outside_test": pd.read_csv(CLEAN / "outside_test.csv")}.items():
        report[split] = {}
        for name, scorer in scorers.items():
            s = scorer(data["text"])
            np.save(ROOT / "models" / f"{split}_{name.lower()}.npy", s)
            result = {"default": measure(data["intent"], s), "strict": measure(data["intent"], s, limits[name])}
            if "source" in data:
                result["accuracy_by_source"] = {
                    src: {"rows": int(m.sum()), "accuracy": round(float(((s >= 0.5) == (data["intent"] == "injection"))[m].mean()), 4)}
                    for src in data["source"].unique()
                    for m in [(data["source"] == src).to_numpy()]
                }
            report[split][name] = result
            print(split, name, json.dumps(result), flush=True)

    sample = pd.concat([g.sample(SAMPLE, random_state=SEED) for _, g in test.groupby("intent")])
    report["disguised"] = {"prompts_per_class": SAMPLE}
    for kind, change in DISGUISES.items():
        # Same cleaning step as any incoming prompt
        texts = sample["text"].map(change).map(clean_text)
        report["disguised"][kind] = {
            n: {"default": rates(sample["intent"], s, 0.5), "strict": rates(sample["intent"], s, limits[n])}
            for n, scorer in scorers.items()
            for s in [scorer(texts)]
        }
        print(kind, json.dumps(report["disguised"][kind]), flush=True)

    # One prompt at a time, as a service would receive them
    texts = test["text"].sample(300, random_state=SEED).tolist()
    for t in texts[:20]:
        predict(model, tok, [t], MAX_LEN, "cpu")
    ms = []
    for t in texts:
        start = time.perf_counter()
        predict(model, tok, [t], MAX_LEN, "cpu")
        ms.append((time.perf_counter() - start) * 1000)
    report["speed"] = {
        "prompts": len(ms),
        "median_ms": round(float(np.median(ms)), 1),
        "p95_ms": round(float(np.percentile(ms, 95)), 1),
        "cpu": platform.processor(),
        "threads": torch.get_num_threads(),
        "model_mb": round((MODEL / "model.safetensors").stat().st_size / 1e6, 1),
    }
    print(json.dumps(report["speed"]))
    (ROOT / "reports" / "final_evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
