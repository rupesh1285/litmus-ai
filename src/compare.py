"""Compare the candidates on validation data and choose the model and the threshold.

The stacked score is an estimate: a logistic regression on the TF-IDF and DistilBERT scores,
cross-validated inside the validation split with near-copy groups kept together. It decides
whether training DistilBERT once more per fold is worth it. The test split is not read here.

Run after src.train_transformer: python -m src.compare
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.metrics import measure
from src.train import build_pipeline

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
SEED = 42


def injection(pipe, x) -> np.ndarray:
    return pipe.predict_proba(x)[:, list(pipe.classes_).index("injection")]


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def gain_ci95(y: np.ndarray, new: np.ndarray, old: np.ndarray, groups: pd.Series) -> dict:
    """Paired bootstrap of new minus old, resampling whole near-copy groups."""
    rng = np.random.default_rng(SEED)
    rows = list(pd.Series(range(len(y))).groupby(groups.to_numpy()).apply(np.array))
    acc, auc = [], []
    for _ in range(1000):
        i = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
        acc.append(((new[i] >= 0.5) == y[i]).mean() - ((old[i] >= 0.5) == y[i]).mean())
        auc.append(roc_auc_score(y[i], new[i]) - roc_auc_score(y[i], old[i]))
    return {k: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])] for k, v in {"accuracy": acc, "roc_auc": auc}.items()}


def main() -> None:
    train, val = pd.read_csv(CLEAN / "train.csv"), pd.read_csv(CLEAN / "val.csv")
    y = val["intent"]
    tfidf = injection(build_pipeline().fit(train["text"], train["intent"]), val["text"])
    bert = np.load(ROOT / "models" / "distilbert" / "val_score.npy")

    x, stacked = logit(np.column_stack([tfidf, bert])), np.zeros(len(val))
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(x, y, val["group"]):
        stacked[b] = injection(LogisticRegression().fit(x[a], y.iloc[a]), x[b])

    results = {}
    for name, s in {"TF-IDF": tfidf, "DistilBERT": bert, "Stacked (estimate)": stacked}.items():
        # Smallest threshold that blocks at most 5% of normal validation prompts
        limit = float(np.quantile(s[(y == "benign").to_numpy()], 0.95, method="higher")) + 1e-9
        results[name] = {**measure(y, s), "at_5pct_threshold": {"threshold": limit, **measure(y, s, limit)}}
    gain = gain_ci95((y == "injection").to_numpy(), stacked, bert, val["group"])
    report = {"models": results, "stacked_minus_distilbert_ci95": gain, "chosen": "DistilBERT"}
    (ROOT / "reports" / "validation_comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
