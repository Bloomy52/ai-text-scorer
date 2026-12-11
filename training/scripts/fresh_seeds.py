"""Pick seed documents for the fresh evaluation benchmark.

Each seed is a HAP-E document from the *test* split: a human-written opening
(chunk 1) and the same human's continuation (chunk 2). generate.py asks current
models to continue the opening, which yields human/AI pairs with identical
genre and topic. Nothing here is ever used for training.

Writes training/fresh/seeds.jsonl. Usage: fresh_seeds.py [--per-genre 50]
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HAPE = ROOT / "data" / "hape"
OUT = ROOT / "fresh"

ap = argparse.ArgumentParser()
ap.add_argument("--per-genre", type=int, default=50)
args = ap.parse_args()


def split_for(group: str) -> str:
    """Same grouping as prepare.py, so seeds come only from its test split."""
    b = int.from_bytes(hashlib.blake2b(("split|" + group).encode("utf-8", "ignore"), digest_size=8).digest(), "big") % 10
    return "train" if b < 8 else "val" if b == 8 else "test"


read = lambda name: {r.doc_id.split("@")[0]: r.text
                     for r in pd.read_parquet(HAPE / f"hape2-text_{name}.parquet").itertuples()}
opening, continuation = read("chunk_1"), read("chunk_2")
keys = sorted(k for k in opening if k in continuation and split_for(f"hape:{k}") == "test")

rng = random.Random(2026)
by_genre: dict[str, list[str]] = {}
for k in keys:
    by_genre.setdefault(k.split("_")[0], []).append(k)

OUT.mkdir(exist_ok=True)
n = 0
with open(OUT / "seeds.jsonl", "w") as fh:
    for genre, ks in sorted(by_genre.items()):
        for k in rng.sample(ks, min(args.per_genre, len(ks))):
            fh.write(json.dumps({"id": f"hape:{k}", "genre": genre, "source": "hape", "licence": "MIT",
                                 "opening": opening[k], "human": continuation[k]}) + "\n")
            n += 1
print(f"wrote {n} seeds from {len(keys)} test-split documents to {OUT / 'seeds.jsonl'}")
