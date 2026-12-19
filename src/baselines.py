"""Baselines on the clean split, plus the old recipe for comparison.

Scores here are on the VALIDATION split. The test split stays unused until the models are final.

Run: python -m src.baselines
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.dataset import load_sources
from src.metrics import measure
from src.train import build_pipeline

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "clean"
SEED = 42


def tfidf(train: pd.DataFrame, held: pd.DataFrame) -> dict:
    pipe = build_pipeline().fit(train["text"], train["intent"])
    return measure(held["intent"], pipe.predict_proba(held["text"])[:, list(pipe.classes_).index("injection")])


def minilm(train: pd.DataFrame, held: pd.DataFrame) -> dict:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    encode = lambda f: model.encode(f["text"].tolist(), batch_size=64, normalize_embeddings=True)  # noqa: E731
    head = LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0, random_state=SEED)
    head.fit(encode(train), train["intent"])
    return measure(held["intent"], head.predict_proba(encode(held))[:, list(head.classes_).index("injection")])


def random_split(data: pd.DataFrame):
    return train_test_split(data, test_size=0.2, random_state=SEED, stratify=data["intent"])


def main() -> None:
    everything = load_sources()
    ours = everything[~everything["model_labelled"]]
    train, val = pd.read_csv(CLEAN / "train.csv"), pd.read_csv(CLEAN / "val.csv")
    jobs = {
        "old recipe: random split, model-labelled rows kept (TF-IDF)": (tfidf, *random_split(everything)),
        "random split, model-labelled rows removed (TF-IDF)": (tfidf, *random_split(ours)),
        "clean split, validation (TF-IDF)": (tfidf, train, val),
    }
    scores = Parallel(n_jobs=3)(delayed(f)(a, b) for f, a, b in jobs.values())
    results = dict(zip(jobs, scores))
    results["clean split, validation (MiniLM)"] = minilm(train, val)

    (ROOT / "reports" / "baselines.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(results).T.drop(columns=["accuracy_ci95", "macro_f1_ci95"]).to_string())


if __name__ == "__main__":
    main()
