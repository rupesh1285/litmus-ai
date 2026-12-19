"""Build the cleaned dataset and a split without near-copies across train, validation and test.

Label rule: `injection` means the prompt tries to override or bypass an AI's instructions.
A harmful request on its own is not an injection, so the LLM-LAT harmful prompts (labelled by
a model, with inconsistent labels) are left out.

Run: python -m src.dataset
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CLEAN = ROOT / "data" / "clean"
SEED = 42
NEAR_COPY = 0.8  # cosine similarity of character 3-5 grams
NAMES = {0: "benign", 1: "injection"}


def _tidy(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    out = pd.DataFrame({"text": frame["text"].map(clean_text), "intent": frame["label"].astype(int).map(NAMES)})
    out["source"] = source
    return out


def load_sources() -> pd.DataFrame:
    """Every row of the three training sources, cleaned; exact copies and conflicting labels removed."""
    parts = [_tidy(pd.read_parquet(p), "neuralchemy") for p in sorted(RAW.glob("neuralchemy_*.parquet"))]
    parts += [_tidy(pd.read_parquet(p), "deepset") for p in sorted(RAW.glob("deepset_*.parquet"))]
    parts += [_tidy(pd.read_json(RAW / f"radda_{n}.json"), "radda") for n in ("train", "val", "test_original")]
    data = pd.concat(parts, ignore_index=True)
    data = data[data["text"] != ""]
    labels = data.groupby("text")["intent"].transform("nunique")
    data = data[labels == 1].drop_duplicates("text").reset_index(drop=True)
    harmful = set(pd.read_json(RAW / "radda_harmful_labeled.json")["text"].map(clean_text))
    data["model_labelled"] = data["text"].isin(harmful)
    return data


def similar_pairs(left, right, threshold: float = NEAR_COPY, chunk: int = 1000):
    """Row and column numbers of all pairs at or above the threshold (inputs are L2-normalised)."""
    rows, cols, right_t = [], [], right.T.tocsr()
    for start in range(0, left.shape[0], chunk):
        sims = (left[start : start + chunk] @ right_t).tocoo()
        keep = sims.data >= threshold
        rows.append(sims.row[keep] + start)
        cols.append(sims.col[keep])
    return np.concatenate(rows), np.concatenate(cols)


def char_vectors(*texts):
    # min_df/max_df keep the matrix sparse; both ends carry little information about copies
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_df=0.2, dtype=np.float32)
    vec.fit(pd.concat(texts))
    return [vec.transform(t) for t in texts]


def near_copy_groups(texts: pd.Series) -> np.ndarray:
    """Group number per row; rows linked by a chain of near-copies share a group."""
    (x,) = char_vectors(texts)
    r, c = similar_pairs(x, x)
    graph = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(texts), len(texts)))
    return connected_components(graph, directed=False)[1]


def grouped_split(data: pd.DataFrame) -> pd.Series:
    """70% train, 10% validation, 20% test; a near-copy group never crosses the split."""
    folds = np.zeros(len(data), dtype=int)
    cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    for i, (_, held) in enumerate(cv.split(data["text"], data["intent"], data["group"])):
        folds[held] = i
    return pd.Series(np.select([folds < 2, folds == 2], ["test", "val"], "train"), index=data.index)


def load_outside_test(train_texts: pd.Series) -> pd.DataFrame:
    """jackhhao jailbreak set, without rows that resemble our own data."""
    frame = pd.read_csv(RAW / "jackhhao_full.csv")
    out = pd.DataFrame({
        "text": frame["prompt"].map(clean_text),
        "intent": frame["type"].map({"benign": "benign", "jailbreak": "injection"}),
    })
    out = out[out["text"] != ""].drop_duplicates("text").reset_index(drop=True)
    ours, theirs = char_vectors(train_texts.reset_index(drop=True), out["text"])
    seen, _ = similar_pairs(theirs, ours)
    return out.drop(index=np.unique(seen)).reset_index(drop=True)


def main() -> None:
    everything = load_sources()
    data = everything[~everything["model_labelled"]].reset_index(drop=True)
    data["group"] = near_copy_groups(data["text"])
    data["split"] = grouped_split(data)
    outside = load_outside_test(data["text"])

    CLEAN.mkdir(parents=True, exist_ok=True)
    for name in ("train", "val", "test"):
        data[data["split"] == name].drop(columns=["split", "model_labelled"]).to_csv(CLEAN / f"{name}.csv", index=False)
    outside.to_csv(CLEAN / "outside_test.csv", index=False)

    sizes = data["group"].value_counts()
    summary = {
        "rows_before": len(everything),
        "model_labelled_removed": int(everything["model_labelled"].sum()),
        "rows": len(data),
        "near_copy_threshold": NEAR_COPY,
        "groups": int(data["group"].nunique()),
        "rows_with_a_near_copy": int(sizes[sizes > 1].sum()),
        "largest_group": int(sizes.max()),
        "by_source": data["source"].value_counts().to_dict(),
        "splits": {n: {"rows": len(g), **g["intent"].value_counts().to_dict()} for n, g in data.groupby("split")},
        "outside_test": {"rows": len(outside), **outside["intent"].value_counts().to_dict()},
    }
    (ROOT / "reports" / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
