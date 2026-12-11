"""Zero-shot candidates using a compact neural language model (distilGPT-2):
perplexity and the Fast-DetectGPT analytic sampling-discrepancy criterion.

Evaluated on a random sample of up to 400 documents per class per set.
Writes artifacts/zeroshot.json.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, Sets, load_docs, metrics  # noqa: E402

device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2").to(device).eval()

docs = load_docs()
texts = {}
with open(ART / "normalized.jsonl") as fh:
    for line in fh:
        r = json.loads(line)
        texts[r["id"]] = r["text"]
sets = Sets(docs)
rng = np.random.default_rng(0)
encoded = {}

def sample_class(indices):
    eligible = []
    for i in rng.permutation(indices):
        if i not in encoded:
            encoded[i] = tok(texts[docs[i]["id"]], truncation=True, max_length=512).input_ids
        if len(encoded[i]) >= 2:
            eligible.append(i)
        if len(eligible) == 400:
            break
    return np.array(eligible, dtype=int)

sample = {k: (sample_class(p), sample_class(n)) for k, (p, n) in sets.report_sets().items()}
rows = np.unique(np.concatenate([np.r_[p, n] for p, n in sample.values()]))

perplexity = np.zeros(len(docs))
curvature = np.zeros(len(docs))
t = time.time()
with torch.no_grad():
    for i in rows:
        ids = torch.tensor([encoded[i]], device=device)
        logp = torch.log_softmax(model(ids).logits[0, :-1].float(), -1)
        target = ids[0, 1:]
        ll = logp.gather(1, target[:, None])[:, 0]
        p = logp.exp()
        mean = (p * logp).sum(-1)
        var = (p * logp.square()).sum(-1) - mean.square()
        perplexity[i] = ll.mean().item()  # higher = more predictable = more AI-like
        curvature[i] = ((ll.sum() - mean.sum()) / var.sum().clamp_min(1e-6).sqrt()).item()
ms = 1000 * (time.time() - t) / len(rows)

n_params = sum(x.numel() for x in model.parameters())
out = {"model": "distilgpt2", "params": n_params, "ms_per_doc_gpu": ms, "eval": {}}
for name, score in (("perplexity", perplexity), ("fast_detectgpt", curvature)):
    out["eval"][name] = {k: metrics(score, p, n) for k, (p, n) in sample.items()}
    print(name)
    for k, m in out["eval"][name].items():
        print(f"   {k:32} auc={m['auc']:.3f} tpr@1%={m['tpr@1%fpr']:.3f}")
print(f"{n_params / 1e6:.1f}M params, {ms:.1f} ms/doc on {device}")
(ART / "zeroshot.json").write_text(json.dumps(out, indent=1))
