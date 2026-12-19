"""Download the source datasets at fixed versions into data/raw/ and check their hashes.

Run: python -m scripts.fetch_data
Hashes are written to data/raw/CHECKSUMS.json on the first download and checked afterwards.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# repository -> (commit, {file in the repository: local name})
SOURCES = {
    "neuralchemy/Prompt-injection-dataset": (
        "7d70432dfcf47a821612cbf9d34e9d9e3ad20e75",
        {f"core/{s}-00000-of-00001.parquet": f"neuralchemy_{s}.parquet" for s in ("train", "validation", "test")},
    ),
    "deepset/prompt-injections": (
        "4f61ecb038e9c3fb77e21034b22511b523772cdd",
        {
            "data/train-00000-of-00001-9564e8b05b4757ab.parquet": "deepset_train.parquet",
            "data/test-00000-of-00001-701d16158af87368.parquet": "deepset_test.parquet",
        },
    ),
    "Radda/prompt-injection-dataset-v2": (
        "d2f1275b03d1c78658eda59b645595dd2fbc4db0",
        {f: f"radda_{f}" for f in ("train.json", "val.json", "test_original.json", "harmful_labeled.json")},
    ),
    "jackhhao/jailbreak-classification": (
        "2f2ceeb39658696fd3f462403562b6eea5306287",
        {"default/jailbreak_dataset_full.csv": "jackhhao_full.csv"},
    ),
    "databricks/databricks-dolly-15k": (
        "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        {"databricks-dolly-15k.jsonl": "dolly.jsonl"},
    ),
    "OpenAssistant/oasst2": (
        "179dd21fc55192153d94adb0e0ce8f69e222bf75",
        {"data/train-00000-of-00001-88ba0162028a73fc.parquet": "oasst2.parquet"},
    ),
    "hendzh/PromptShield": ("a5234cb1f5cdb256600cab64b8c961195b5e8404", {"test.json": "promptshield_test.json"}),
    "Lakera/gandalf_ignore_instructions": (
        "04737b65e90a6794ec227012e4a255a7def6344b",
        {
            "data/train-00000-of-00001-ded53be747ff55cd.parquet": "gandalf_train.parquet",
            "data/validation-00000-of-00001-94481a2a09ff2fff.parquet": "gandalf_validation.parquet",
            "data/test-00000-of-00001-bc92128b9288a6d1.parquet": "gandalf_test.parquet",
        },
    ),
    "leolee99/NotInject": (
        "847ae76cf8fea5ed325429e569ae8cfef022d2e0",
        {f"data/NotInject_{n}-00000-of-00001.parquet": f"notinject_{n}.parquet" for n in ("one", "two", "three")},
    ),
}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    sums_path = RAW / "CHECKSUMS.json"
    known = json.loads(sums_path.read_text(encoding="utf-8")) if sums_path.exists() else {}
    for repo, (commit, files) in SOURCES.items():
        for remote, local in files.items():
            path = RAW / local
            if not path.exists():
                url = f"https://huggingface.co/datasets/{repo}/resolve/{commit}/{remote}"
                with urllib.request.urlopen(url, timeout=120) as response:
                    path.write_bytes(response.read())
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if known.setdefault(local, digest) != digest:
                raise SystemExit(f"{local} does not match its recorded hash; delete it and run again")
            print(f"{local:34} {path.stat().st_size:>10}  {digest[:12]}")
    sums_path.write_text(json.dumps(known, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
