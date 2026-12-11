"""Neural candidates: a byte-level CNN trained from scratch, and fine-tuned
compact transformers.

Usage: neural.py {charcnn|bert-tiny|electra-small|minilm-l6} [--epochs N]

Saves per-document logits to artifacts/scores/<name>.npy and the model to
artifacts/neural/<name>/.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ART, Sets, load_docs, metrics, ood_dev_summary  # noqa: E402

PRETRAINED = {
    # name: (hugging face id, licence, learning rate)
    "bert-tiny": ("prajjwal1/bert-tiny", "MIT", 1.2e-4),
    "electra-small": ("google/electra-small-discriminator", "Apache-2.0", 6e-5),
    "minilm-l6": ("nreimers/MiniLM-L6-H384-uncased", "MIT", 4e-5),
}
MAX_TOKENS = 256
MAX_BYTES = 1024

ap = argparse.ArgumentParser()
ap.add_argument("name", choices=["charcnn", *PRETRAINED])
ap.add_argument("--epochs", type=int, default=2)
args = ap.parse_args()

torch.manual_seed(0)
random.seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"

docs = load_docs()
text_by_id = {}
with open(ART / "normalized.jsonl") as fh:
    for line in fh:
        r = json.loads(line)
        text_by_id[r["id"]] = r["text"]
texts = [text_by_id[d["id"]] for d in docs]
sets = Sets(docs)
y = sets.label
train = sets.where("train")
pos_weight = float((y[train] == 0).sum() / (y[train] == 1).sum())


class CharCNN(nn.Module):
    """Byte embedding, then strided 1-D convolutions and mean+max pooling."""

    def __init__(self, width=128):
        super().__init__()
        self.emb = nn.Embedding(257, 32, padding_idx=0)
        layers, c = [], 32
        for kernel, stride in ((7, 2), (5, 2), (5, 2), (3, 1), (3, 1)):
            layers += [nn.Conv1d(c, width, kernel, stride, kernel // 2), nn.GELU(), nn.BatchNorm1d(width)]
            c = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * width, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))

    def forward(self, x):
        h = self.body(self.emb(x).transpose(1, 2))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], -1)).squeeze(-1)


if args.name == "charcnn":
    model = CharCNN()
    lr, window = 2e-3, MAX_BYTES
    encoded = [np.frombuffer(t.lower().encode()[:6000], np.uint8).astype(np.int64) + 1 for t in texts]

    def make_batch(rows, offsets):
        x = np.zeros((len(rows), window), np.int64)
        for k, (i, o) in enumerate(zip(rows, offsets)):
            s = encoded[i][o:o + window]
            x[k, : len(s)] = s
        return (torch.from_numpy(x).to(device),)

    forward = model
else:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    hf, _, lr = PRETRAINED[args.name]
    # The bert-tiny repository has no tokenizer files; it uses BERT's vocabulary.
    tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased" if args.name == "bert-tiny" else hf)
    if args.name == "bert-tiny":  # its config.json predates the `model_type` key
        from transformers import BertForSequenceClassification as Loader
    else:
        Loader = AutoModelForSequenceClassification
    model = Loader.from_pretrained(hf, num_labels=1)
    window = MAX_TOKENS - 2
    encoded = [np.array(e, np.int64) for e in
               tok(texts, add_special_tokens=False, truncation=True, max_length=1400)["input_ids"]]

    def make_batch(rows, offsets):
        seqs = [[tok.cls_token_id, *encoded[i][o:o + window].tolist(), tok.sep_token_id]
                for i, o in zip(rows, offsets)]
        n = max(map(len, seqs))
        n = min(MAX_TOKENS, math.ceil(n / 32) * 32)  # few shapes keeps MPS fast
        ids = np.full((len(seqs), n), tok.pad_token_id, np.int64)
        mask = np.zeros((len(seqs), n), np.int64)
        for k, s in enumerate(seqs):
            ids[k, : len(s)] = s
            mask[k, : len(s)] = 1
        return torch.from_numpy(ids).to(device), torch.from_numpy(mask).to(device)

    def forward(ids, mask):
        return model(input_ids=ids, attention_mask=mask).logits.squeeze(-1)

model.to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"{args.name}: {n_params / 1e6:.2f}M parameters on {device}", flush=True)

BATCH = 48
steps = math.ceil(len(train) / BATCH) * args.epochs
opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1, anneal_strategy="linear")
loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))

model.train()
t, step = time.time(), 0
for epoch in range(args.epochs):
    order = np.random.permutation(train)
    for b in range(0, len(order), BATCH):
        rows = order[b:b + BATCH]
        offsets = [random.randrange(0, max(1, len(encoded[i]) - window + 1)) for i in rows]
        logits = forward(*make_batch(rows, offsets))
        target = torch.tensor(y[rows], dtype=torch.float32, device=device)
        loss = loss_fn(logits, target)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        if step % 250 == 0:
            print(f"  step {step}/{steps} loss {loss.item():.3f}  {step / (time.time() - t):.1f} it/s", flush=True)


@torch.no_grad()
def predict(rows):
    """Mean logit over up to four consecutive windows of each document."""
    jobs = []
    for i in rows:
        n = len(encoded[i])
        starts = list(range(0, max(n - window // 3, 1), window))[:4]
        jobs += [(i, o) for o in starts]
    jobs.sort(key=lambda j: min(window, len(encoded[j[0]]) - j[1]))
    total = np.zeros(len(docs))
    count = np.zeros(len(docs))
    for b in range(0, len(jobs), 96):
        chunk = jobs[b:b + 96]
        out = forward(*make_batch([j[0] for j in chunk], [j[1] for j in chunk])).cpu().numpy()
        for (i, _), v in zip(chunk, out):
            total[i] += v
            count[i] += 1
    return total / np.maximum(count, 1)


model.eval()
rows = np.flatnonzero(sets.split != "train")
score = predict(rows)
np.save(ART / "scores" / f"{args.name}.npy", score)
out = ART / "neural" / args.name
out.mkdir(parents=True, exist_ok=True)
if args.name == "charcnn":
    torch.save(model.state_dict(), out / "model.pt")
else:
    model.save_pretrained(out)
    tok.save_pretrained(out)

res = {k: metrics(score, p, n) for k, (p, n) in sets.report_sets().items()}
(out / "eval.json").write_text(json.dumps({"params": n_params, "train_seconds": time.time() - t, "eval": res,
                                             "ood_dev": ood_dev_summary(score, sets)}, indent=1))
for k, m in res.items():
    print(f"   {k:24} auc={m['auc']:.4f}  tpr@1%={m['tpr@1%fpr']:.3f}  tpr@5%={m['tpr@5%fpr']:.3f}")
