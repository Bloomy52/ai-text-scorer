"""Build one JSONL corpus with leakage-safe splits from the raw downloads.

Splits
  train / val / test  grouped by source document or prompt (80/10/10)
  lm                  human web text used only for the reference language model
  unseen_gen          LMArena model families held out from training (prompts may overlap)
  unseen_domain       a RAID domain (reviews) that never appears in training
  attack              RAID adversarially modified text from test groups
  ext_*               datasets that are never used for training

label: 1 = AI, 0 = human.
"""
import ast
import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "artifacts"
OUT.mkdir(exist_ok=True)
csv.field_size_limit(sys.maxsize)

SEED = 1234
rng = random.Random(SEED)

HELD_OUT_FAMILIES = ("claude", "grok", "kimi")
UNSEEN_DOMAIN = "reviews"
WORD = re.compile(r"\S+")

docs: list[dict] = []


def h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "ignore"), digest_size=8).digest(), "big")


def split_for(group: str) -> str:
    b = h("split|" + group) % 10
    return "train" if b < 8 else "val" if b == 8 else "test"


def crop(text: str, lo=60, hi=600) -> str | None:
    """Random contiguous excerpt with a log-uniform target length.

    Applied identically to both classes so length carries no label signal.
    """
    if not isinstance(text, str):
        return None
    spans = [m.span() for m in WORD.finditer(text)]
    if len(spans) < 40:
        return None
    target = int(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    if len(spans) <= target:
        return text.strip()
    start = rng.randrange(0, len(spans) - target + 1)
    # Move to the next sentence start if one is close.
    for i in range(start, min(start + 30, len(spans) - target + 1)):
        if i == 0 or text[spans[i - 1][1] - 1] in ".!?\n":
            start = i
            break
    end = start + target - 1
    for i in range(end, min(end + 30, len(spans))):
        end = i
        if text[spans[i][1] - 1] in ".!?":
            break
    return text[spans[start][0]:spans[end][1]]


def head(text: str, max_words=1000) -> str:
    spans = [m.span() for m in WORD.finditer(text)]
    return text.strip() if len(spans) <= max_words else text[: spans[max_words - 1][1]]


def add(text, label, source, split, group, domain="", generator="", tag=""):
    if text is None:
        return
    docs.append(dict(text=text, label=label, source=source, split=split, group=group,
                     domain=domain, generator=generator or ("human" if label == 0 else ""), tag=tag))


def english(text: str) -> bool:
    sample = text[:2000]
    if not sample:
        return False
    ascii_letters = sum(c.isascii() for c in sample) / len(sample)
    low = " " + sample.lower() + " "
    return ascii_letters > 0.95 and sum(f" {w} " in low for w in ("the", "and", "of", "to", "a", "is", "i")) >= 3


# ---------------------------------------------------------------- RAID (MIT)
def load_raid():
    n = 0
    for chunk in pd.read_csv(DATA / "raid" / "train.csv", chunksize=100_000,
                             usecols=["source_id", "model", "attack", "domain", "generation"]):
        r = pd.Series([rng.random() for _ in range(len(chunk))], index=chunk.index)
        human = chunk.model == "human"
        clean = chunk.attack == "none"
        keep = ((human & clean)
                | (~human & clean & (r < 0.055))
                | (human & ~clean & (r < 0.022))
                | (~human & ~clean & (r < 0.0018)))
        for row in chunk[keep].itertuples():
            if not isinstance(row.generation, str):
                continue
            group = f"raid:{row.source_id}"
            split = split_for(group)
            attacked = row.attack != "none"
            if row.domain == UNSEEN_DOMAIN:
                if attacked:
                    continue
                split = "unseen_domain"
            elif attacked:
                if split == "val":
                    continue
                if split == "test":
                    split = "attack"
            add(crop(row.generation), 0 if row.model == "human" else 1, "raid", split, group,
                row.domain, row.model, row.attack if attacked else "")
        n += len(chunk)
        print(f"  raid rows scanned {n:,}", flush=True)


# ---------------------------------------------------------- MAGE (Apache-2.0)
def load_mage():
    df = pd.read_csv(DATA / "mage" / "train.csv").sample(frac=1, random_state=SEED)
    per_src = Counter()
    for row in df.itertuples():
        if not isinstance(row.text, str):
            continue
        domain, _, rest = row.src.partition("_")
        is_human = row.label == 1  # MAGE convention: 1 = human
        key = (domain, "human") if is_human else row.src
        if per_src[key] >= (3200 if is_human else 75):
            continue
        per_src[key] += 1
        # "continuation" outputs repeat the opening of a human document, so the
        # opening words identify the group.
        words = re.findall(r"[a-z0-9]+", row.text.lower())[:10]
        group = "mage:" + " ".join(words)
        gen = "" if is_human else rest.replace("machine_", "").split("_", 1)[-1]
        add(crop(row.text), 0 if is_human else 1, "mage", split_for(group), group, domain, gen)


# ----------------------------------------------------------- LMArena (CC-BY)
def assistant_text(conv) -> str:
    for turn in conv:
        if turn["role"] == "assistant":
            return "\n".join(p["text"] for p in turn["content"] if p["type"] == "text" and p["text"])
    return ""


def user_text(conv) -> str:
    for turn in conv:
        if turn["role"] == "user":
            return " ".join(p["text"] or "" for p in turn["content"] if p["type"] == "text")
    return ""


def load_arena():
    per_model = Counter()
    for path in sorted((DATA / "arena").glob("*.parquet")):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=1000, columns=[
                "model_a", "model_b", "conversation_a", "conversation_b", "language", "is_code"]):
            for row in batch.to_pylist():
                if row["language"] != "en" or row["is_code"]:
                    continue
                side = rng.choice("ab")  # one response per prompt
                model = row[f"model_{side}"]
                conv = row[f"conversation_{side}"]
                if per_model[model] >= 1100:
                    continue
                text = assistant_text(conv)
                if "```" in text or not english(text):
                    continue
                text = crop(text)
                if text is None:
                    continue
                per_model[model] += 1
                group = f"arena:{h(user_text(conv))}"
                split = "unseen_gen" if any(f in model for f in HELD_OUT_FAMILIES) else split_for(group)
                add(text, 1, "arena", split, group, "chat", model)


# ---------------------------------------------------------- FineWeb (ODC-By)
def load_fineweb():
    df = pd.read_parquet(DATA / "fineweb" / "sample.parquet").sample(frac=1, random_state=SEED)
    lm = used = 0
    for row in df.itertuples():
        if row.language_score < 0.9:
            continue
        host = re.sub(r"^https?://(www\.)?", "", row.url or "").split("/")[0]
        group = f"web:{host}"
        # The reference-LM slice is separated by host from classifier data.
        if h("lm|" + group) % 5 < 2:
            if lm < 16000:
                add(head(row.text, 1500), 0, "fineweb", "lm", group, "web")
                lm += 1
        elif used < 24000:
            add(crop(row.text), 0, "fineweb", split_for(group), group, "web")
            used += 1


# ------------------------------------------------------------ HAP-E-2 (MIT)
def load_hape():
    """Parallel corpus: humans and LLMs continue the same seed text, so genre
    and topic carry no label signal. Claude is held out from training."""
    read = lambda name: dict(
        (r.doc_id.split("@")[0], r.text)
        for r in pd.read_parquet(DATA / "hape" / f"hape2-text_{name}.parquet").itertuples())
    models = ["Meta-Llama-3-8B-Instruct", "Meta-Llama-3-70B-Instruct", "gemma-2-27b-it",
              "gpt-4o-2024-08-06", "gpt-4o-mini-2024-07-18", "gpt-5-mini-2025-08-07"]
    human = [read("chunk_1"), read("chunk_2")]
    ai = {m: read(m) for m in models}
    claude = read("claude-haiku-4-5-20251001")
    for key in sorted(human[1]):
        group = f"hape:{key}"
        split = split_for(group)
        genre = key.split("_")[0]
        for chunk in human:
            if key in chunk:
                add(crop(chunk[key]), 0, "hape", split, group, genre)
        for m in rng.sample(models, 2):
            if key in ai[m]:
                add(crop(ai[m][key]), 1, "hape", split, group, genre, m)
        if split == "test" and key in claude:
            add(crop(claude[key]), 1, "hape", "unseen_gen_genre", group, genre, "claude-haiku-4-5")


# ------------------------------------------------------------ Evaluation only
def load_hc3():
    count = Counter()
    lines = (DATA / "hc3" / "all.jsonl").read_text().splitlines()
    rng.shuffle(lines)
    for line in lines:
        r = json.loads(line)
        domain = r.get("source", "")
        if domain == "reddit_eli5":  # shares source material with MAGE ELI5
            continue
        for label, key in ((0, "human_answers"), (1, "chatgpt_answers")):
            answers = [a for a in r[key] if isinstance(a, str) and len(a.split()) >= 60]
            if answers and count[(domain, label)] < 250:
                count[(domain, label)] += 1
                add(head(answers[0]), label, "hc3", "ext_hc3", f"hc3:{h(r['question'])}", domain,
                    "chatgpt-2022" if label else "")


def load_textsight():
    for path in sorted((DATA / "textsight").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            is_ai = path.name.startswith("ai_")
            domain = path.stem.replace("human_", "").replace("ai_generated_2026-09-29", "ai_2026")
            add(head(r["text"]), int(is_ai), "textsight", "ext_textsight", f"ts:{r['id']}",
                domain, r["source"] if is_ai else "")


def load_wag():
    df = pd.read_parquet(DATA / "wag" / "benchmark.parquet")
    for r in df[df.text_available & (df.lang == "en")].itertuples():
        label = 0 if r.label == "human" else 1
        add(head(r.text), label, "wag", "ext_wag", f"wag:{r.id}", r.group,
            r.generator if isinstance(r.generator, str) else "", r.label)


def load_apteval():
    orig = pd.read_csv(DATA / "apteval" / "original.csv")
    for r in orig.itertuples():
        add(head(r.generation), 0, "apteval", "ext_apteval", f"apt:{r.id}", r.domain, tag="original")
    pol = pd.read_csv(DATA / "apteval" / "merged_apt_eval_dataset.csv")
    pol = pol[pol.polish_type != "pure-hwt"].sample(n=2500, random_state=SEED)
    for r in pol.itertuples():
        if not isinstance(r.generation, str):
            continue
        level = r.polishing_degree if isinstance(r.polishing_degree, str) else f"pct_{int(r.polishing_percent):02d}"
        add(head(r.generation), 1, "apteval", "ext_apteval", f"apt:{r.id}", r.domain, r.polisher, level)


def load_beemo():
    df = pd.read_parquet(DATA / "beemo" / "train-00000-of-00001.parquet")
    for r in df.sample(n=700, random_state=SEED).to_dict("records"):
        group = f"beemo:{r['prompt_id']}"
        variants = [("human_written", 0, r["human_output"]), ("ai_raw", 1, r["model_output"]),
                    ("ai_human_edited", 1, r["human_edits"])]
        for column, tag in (("gpt-4o_edits", "ai_gpt4o_edited"), ("llama-3.1-70b_edits", "ai_llama_edited")):
            value = r[column]
            if isinstance(value, str):
                edits = ast.literal_eval(value)
                if edits and edits[0]:
                    variants.append((tag, 1, next(iter(edits[0].values()))))
        for tag, label, text in variants:
            if isinstance(text, str) and len(text.split()) >= 40:
                add(head(text), label, "beemo", "ext_beemo", group, r["category"],
                    r["model"] if label else "", tag)


# ------------------------------------------------------------------ Leakage
def shingles(text: str, k=8):
    w = re.findall(r"[a-z0-9]+", text.lower())
    out = set()
    for i in range(len(w) - k + 1):
        x = h(" ".join(w[i:i + k]))
        if x % 3 == 0:  # consistent sampling keeps memory bounded
            out.add(x)
    return out


def remove_leakage():
    global docs
    seen = set()
    unique = []
    for d in docs:
        key = h(" ".join(re.findall(r"[a-z0-9]+", d["text"].lower())))
        if key not in seen:
            seen.add(key)
            unique.append(d)
    exact = len(docs) - len(unique)

    train_index = set()
    for d in unique:
        if d["split"] in ("train", "lm"):
            train_index |= shingles(d["text"])
    kept, dropped = [], Counter()
    for d in unique:
        if d["split"] not in ("train", "lm"):
            s = shingles(d["text"])
            # Attacked copies and held-out splits must not share passages with training.
            if s and len(s & train_index) / len(s) > 0.25:
                dropped[d["split"]] += 1
                continue
        kept.append(d)
    docs = kept
    return exact, dict(dropped)


for fn in (load_raid, load_mage, load_arena, load_fineweb, load_hc3, load_textsight,
           load_wag, load_apteval, load_beemo, load_hape):
    before = len(docs)
    fn()
    print(f"{fn.__name__}: +{len(docs) - before}", flush=True)

exact, overlap = remove_leakage()
print("exact duplicates removed:", exact)
print("eval docs removed for overlap with train:", overlap)

rng.shuffle(docs)
with open(OUT / "corpus.jsonl", "w") as fh:
    for i, d in enumerate(docs):
        d["id"] = i
        fh.write(json.dumps(d) + "\n")  # ASCII: Node splits lines on U+2028

summary = defaultdict(lambda: [0, 0])
for d in docs:
    summary[(d["split"], d["source"])][d["label"]] += 1
report = {"exact_duplicates_removed": exact, "overlap_removed": overlap,
          "counts": [{"split": s, "source": src, "human": c[0], "ai": c[1]}
                     for (s, src), c in sorted(summary.items())]}
(OUT / "corpus_summary.json").write_text(json.dumps(report, indent=1))
for row in report["counts"]:
    print(f'{row["split"]:14} {row["source"]:10} human={row["human"]:6} ai={row["ai"]:6}')
