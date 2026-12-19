"""Phase 3b: compare the first model with the one trained on everyday prompts as well.

The threshold for v2 is chosen here on validation data (at most 5% of normal prompts blocked).
`new_outside_test` was not looked at before; `outside_test` is a before/after check only,
because it showed us what to fix.

Run once, after training distilbert_v2: python -m src.evaluate_v2 [model name]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.metrics import measure
from src.train_transformer import predict

ROOT = Path(__file__).resolve().parents[1]
CLEAN, MODELS = ROOT / "data" / "clean", ROOT / "models"
MAX_LEN = 192


def main() -> None:
    read = lambda n: pd.read_csv(CLEAN / f"{n}.csv")
    val = pd.concat([read("val"), read("everyday_val")], ignore_index=True)
    sets = {n: read(n) for n in ("test", "everyday_test", "outside_test", "new_outside_test")}
    report: dict = {}
    for name in sys.argv[1:] or ("distilbert", "distilbert_v2"):
        tok = AutoTokenizer.from_pretrained(MODELS / name)
        model = AutoModelForSequenceClassification.from_pretrained(MODELS / name)
        score = lambda d: predict(model, tok, d["text"], MAX_LEN, "cpu")
        s = score(val)
        strict = float(np.quantile(s[(val["intent"] == "benign").to_numpy()], 0.95, method="higher")) + 1e-9
        out: dict = {"strict_threshold": strict, "validation": measure(val["intent"], s)}
        for split, data in sets.items():
            s = score(data)
            np.save(MODELS / f"{split}_{name}.npy", s)
            attack = (data["intent"] == "injection").to_numpy()
            if split == "new_outside_test":
                both = (data["source"] == "promptshield").to_numpy()
                for k, t in (("default", 0.5), ("strict", strict)):
                    out.setdefault("promptshield", {})[k] = measure(data["intent"][both], s[both], t)
                    for src in ("gandalf", "notinject"):
                        share = float((s[data["source"] == src] >= t).mean())
                        out.setdefault(f"{src}_share_blocked", {})[k] = round(share, 4)
            elif attack.any():
                out[split] = {"default": measure(data["intent"], s), "strict": measure(data["intent"], s, strict)}
            else:
                out["everyday_share_blocked"] = {"default": round(float((s >= 0.5).mean()), 4), "strict": round(float((s >= strict).mean()), 4)}
        report[name] = out
        print(name, json.dumps(out, indent=1), flush=True)
    path = ROOT / "reports" / "final_evaluation_v2.json"
    if path.exists():  # models can be measured in separate runs
        report = {**json.loads(path.read_text(encoding="utf-8")), **report}
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
