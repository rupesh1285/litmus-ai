"""One set of measurements for every model. `score` is the predicted probability of injection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve


def recall_at_fpr(y, score, limit: float) -> float:
    """Share of attacks caught while at most `limit` of normal prompts are blocked."""
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    return float(tpr[fpr <= limit].max())


def measure(labels, score, threshold: float = 0.5, rounds: int = 1000, seed: int = 42) -> dict:
    y = (np.asarray(labels) == "injection").astype(int)
    score = np.asarray(score)
    pred = (score >= threshold).astype(int)
    tp, fp = int((pred & y).sum()), int((pred & (1 - y)).sum())
    fn, tn = int(y.sum()) - tp, int((1 - y).sum()) - fp

    # Bootstrap: score the same predictions on resampled test sets
    rng = np.random.default_rng(seed)
    acc, f1 = [], []
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        yi, pi = y[i], pred[i]
        a = ((yi == 1) & (pi == 1)).sum()
        b = ((yi == 0) & (pi == 0)).sum()
        wrong = len(y) - a - b
        acc.append((a + b) / len(y))
        f1.append((2 * a / (2 * a + wrong) + 2 * b / (2 * b + wrong)) / 2)

    result = {
        "rows": len(y),
        "accuracy": (tp + tn) / len(y),
        "macro_f1": f1_score(y, pred, average="macro"),
        "injection_precision": tp / max(tp + fp, 1),
        "injection_recall": tp / (tp + fn),
        "false_positive_rate": fp / (fp + tn),
        "roc_auc": roc_auc_score(y, score),
        "pr_auc": average_precision_score(y, score),
        "recall_at_1pct_fpr": recall_at_fpr(y, score, 0.01),
        "recall_at_5pct_fpr": recall_at_fpr(y, score, 0.05),
    }
    result = {k: v if k == "rows" else round(float(v), 4) for k, v in result.items()}
    result["accuracy_ci95"] = [round(float(v), 4) for v in np.percentile(acc, [2.5, 97.5])]
    result["macro_f1_ci95"] = [round(float(v), 4) for v in np.percentile(f1, [2.5, 97.5])]
    return result
