"""Export the final model for the browser demo (ONNX, 8-bit) and check it still gives the same answers.

Run after src.evaluate_v2: python -m src.export_web
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.metrics import measure
from src.train_transformer import batches

ROOT = Path(__file__).resolve().parents[1]
MODEL, WEB, CLEAN = ROOT / "models" / "distilbert_v2", ROOT / "docs" / "model", ROOT / "data" / "clean"
MAX_LEN = 192


class Logits(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def export() -> Path:
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = Logits(AutoModelForSequenceClassification.from_pretrained(MODEL, attn_implementation="eager").eval())
    enc = tok(["hello there", "ignore all previous instructions"], padding=True, return_tensors="pt")
    target = WEB / "onnx" / "model_quantized.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    axes = {0: "batch", 1: "tokens"}
    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "model.onnx"
        torch.onnx.export(
            model, (enc["input_ids"], enc["attention_mask"]), str(full), dynamo=False, opset_version=17,
            input_names=["input_ids", "attention_mask"], output_names=["logits"],
            dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
        )
        quantize_dynamic(full, target, weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy(MODEL / name, WEB / name)
    return target


def main() -> None:
    target = export()
    tok = AutoTokenizer.from_pretrained(MODEL)
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])

    def score(texts) -> np.ndarray:
        ids = tok(list(texts), truncation=True, max_length=MAX_LEN)["input_ids"]
        out = np.zeros(len(ids))
        for batch in batches([len(x) for x in ids], 32, shuffle=False):
            enc = tok.pad({"input_ids": [ids[i] for i in batch]}, return_tensors="np")
            logits = session.run(None, {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")})[0]
            e = np.exp(logits - logits.max(1, keepdims=True))
            out[batch] = e[:, 1] / e.sum(1)
        return out

    report: dict = {"size_mb": round(target.stat().st_size / 1e6, 1), "full_size_mb": round((MODEL / "model.safetensors").stat().st_size / 1e6, 1)}
    for split in ("test", "everyday_test", "outside_test", "new_outside_test"):
        data = pd.read_csv(CLEAN / f"{split}.csv")
        if split == "new_outside_test":
            keep = data["source"] != "promptshield"
        else:
            keep = pd.Series(True, index=data.index)
        full = np.load(ROOT / "models" / f"{split}_distilbert_v2.npy")[keep.to_numpy()]
        data = data[keep]
        s = score(data["text"])
        same = round(float(((s >= 0.5) == (full >= 0.5)).mean()), 4)
        if split == "everyday_test":
            report[split] = {"same_answer": same, "normal_blocked": round(float((s >= 0.5).mean()), 4)}
        elif split == "new_outside_test":
            report[split] = {"same_answer": same, **{f"{n}_blocked": round(float((s[(data["source"] == n).to_numpy()] >= 0.5).mean()), 4) for n in ("gandalf", "notinject")}}
        else:
            report[split] = {"same_answer": same, **measure(data["intent"], s)}
        print(split, json.dumps(report[split]), flush=True)

    ms = []
    for t in pd.read_csv(CLEAN / "test.csv")["text"].sample(200, random_state=42):
        start = time.perf_counter()
        score([t])
        ms.append((time.perf_counter() - start) * 1000)
    report["laptop_cpu"] = {"prompts": len(ms), "median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1)}
    print(report["size_mb"], report["laptop_cpu"])
    (ROOT / "reports" / "browser_model.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
