import numpy as np
import pandas as pd
import pytest

from src.dataset import grouped_split, near_copy_groups
from src.metrics import measure


def test_near_copies_share_a_group_and_never_cross_the_split():
    topics = ["weather in paris", "train a puppy", "bake sourdough bread", "fix a flat tyre", "learn the violin",
              "plan a garden", "paint a fence", "write a poem", "read a map", "clean a camera"]
    texts = []
    for i, topic in enumerate(topics * 3):
        base = f"please tell me how to {topic} number {i} {'abcdefghijklmnopqrstuvwxyzabcd'[i] * 12}"
        texts += [base, base + " now"]
    data = pd.DataFrame({"text": texts, "intent": ["benign", "benign", "injection", "injection"] * 15})
    data["group"] = near_copy_groups(data["text"])
    assert all(data["group"].iloc[i] == data["group"].iloc[i + 1] for i in range(0, len(data), 2))
    data["split"] = grouped_split(data)
    assert set(data["split"]) == {"train", "val", "test"}
    assert data.groupby("group")["split"].nunique().max() == 1


def test_measure_matches_hand_counts():
    labels = ["injection"] * 4 + ["benign"] * 6
    score = np.array([0.9, 0.8, 0.7, 0.2, 0.6, 0.1, 0.1, 0.1, 0.1, 0.1])
    m = measure(labels, score, rounds=50)
    assert m["accuracy"] == 0.8
    assert m["injection_precision"] == 0.75
    assert m["injection_recall"] == 0.75
    assert m["false_positive_rate"] == pytest.approx(1 / 6, abs=1e-4)
    assert m["recall_at_1pct_fpr"] == 0.75
    assert m["accuracy_ci95"][0] <= m["accuracy"] <= m["accuracy_ci95"][1]
