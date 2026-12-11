"""Export a fine-tuned transformer to int8 ONNX and score the corpus with the
exported file, so calibration and reported accuracy describe exactly what ships.

Usage: export_neural.py <name>
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, ROOT, Sets, load_docs, metrics  # noqa: E402

name = sys.argv[1]
src = ART / "neural" / name
out = ROOT.parent / "public" / "model" / "enhanced"
out.mkdir(parents=True, exist_ok=True)

model = AutoModelForSequenceClassification.from_pretrained(src, attn_implementation="eager").eval()
tok = AutoTokenizer.from_pretrained(src)


class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask,
                      token_type_ids=torch.zeros_like(input_ids)).logits[:, 0]


fp32 = ART / "neural" / f"{name}.onnx"
dummy = (torch.ones(2, 16, dtype=torch.long), torch.ones(2, 16, dtype=torch.long))
torch.onnx.export(
    Wrapper(model), dummy, str(fp32),
    input_names=["input_ids", "attention_mask"], output_names=["logit"],
    dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}, "logit": {0: "b"}},
    opset_version=17, dynamo=False,
)
quantize_dynamic(str(fp32), str(out / "model.onnx"), weight_type=QuantType.QInt8)
vocab = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
(out / "vocab.txt").write_text("\n".join(t for t, _ in vocab))
print(f"fp32 {fp32.stat().st_size / 1e6:.1f} MB -> int8 {(out / 'model.onnx').stat().st_size / 1e6:.1f} MB")

# ---------------------------------------------------------------- score corpus
docs = load_docs()
texts = {}
with open(ART / "normalized.jsonl") as fh:
    for line in fh:
        r = json.loads(line)
        texts[r["id"]] = r["text"]
sets = Sets(docs)
rows = np.flatnonzero(sets.split != "train")

WINDOW, MAX_WINDOWS = 254, 8
opts = ort.SessionOptions()
session = ort.InferenceSession(str(out / "model.onnx"), opts, providers=["CPUExecutionProvider"])
encoded = tok([texts[docs[i]["id"]] for i in rows], add_special_tokens=False,
              truncation=True, max_length=WINDOW * MAX_WINDOWS)["input_ids"]


def windows(ids):
    """Consecutive windows; a final sliver is dropped. Mirrors src/engine/neural.ts."""
    starts = range(0, max(len(ids) - WINDOW // 3, 1), WINDOW)
    return [ids[s:s + WINDOW] for s in list(starts)[:MAX_WINDOWS]]


score = np.zeros(len(docs))
for k, (i, ids) in enumerate(zip(rows, encoded)):
    values = []
    # One window per call: dynamic quantisation makes batched results depend on padding.
    for w in windows(ids):
        x = np.array([[tok.cls_token_id, *w, tok.sep_token_id]], np.int64)
        values.append(session.run(None, {"input_ids": x, "attention_mask": np.ones_like(x)})[0][0])
    score[i] = float(np.mean(values))
    if k % 10000 == 0:
        print(f"  scored {k}/{len(rows)}", flush=True)
np.save(ART / "scores" / f"{name}-int8.npy", score)

res = {k: metrics(score, p, n) for k, (p, n) in sets.report_sets().items()}
(ART / "neural" / f"{name}-int8.eval.json").write_text(json.dumps(
    {"bytes": (out / "model.onnx").stat().st_size, "eval": res, "ood_dev": ood_dev_summary(score, sets)}, indent=1))
for k, m in res.items():
    print(f"   {k:32} auc={m['auc']:.4f}  tpr@1%={m['tpr@1%fpr']:.3f}")

# Reference tokenisations for the TypeScript parity test.
sample = rows[:: max(1, len(rows) // 400)][:400]
parity = [{"text": texts[docs[i]["id"]][:1500],
           "ids": tok(texts[docs[i]["id"]][:1500], add_special_tokens=False)["input_ids"]} for i in sample]
(ART / "tokenizer_parity.json").write_text(json.dumps(parity))
print("done")
