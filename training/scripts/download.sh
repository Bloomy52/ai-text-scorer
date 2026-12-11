#!/usr/bin/env bash
# Downloads every dataset into its own directory under training/data/.
# Sources and licences are listed in docs/DATA.md.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)/data"
HF=https://huggingface.co/datasets

get() { # get <dir> <repo> <path-in-repo>
  mkdir -p "$ROOT/$1"
  local out="$ROOT/$1/$(basename "$3")"
  if [ -f "$out.done" ]; then echo "have $out"; return; fi
  echo "get  $2/$3"
  curl -fsSL --retry 5 --retry-delay 5 -C - -o "$out" "$HF/$2/resolve/main/$3"
  touch "$out.done"
}

# --- training sources ---
get mage yaful/MAGE train.csv
get mage yaful/MAGE valid.csv
get mage yaful/MAGE test.csv
for i in 0 1 2 3 4; do
  get arena lmarena-ai/arena-human-preference-140k "data/train-0000$i-of-00007.parquet"
done
for f in chunk_1 chunk_2 Meta-Llama-3-8B-Instruct Meta-Llama-3-70B-Instruct gemma-2-27b-it \
         gpt-4o-2024-08-06 gpt-4o-mini-2024-07-18 gpt-5-mini-2025-08-07 claude-haiku-4-5-20251001; do
  get hape browndw/human-ai-parallel-corpus-2 "text_data/hape2-text_$f.parquet"
done
# --- evaluation-only sources ---
get hc3 Hello-SimpleAI/HC3 all.jsonl
get apteval smksaha/apt-eval merged_apt_eval_dataset.csv
get apteval smksaha/apt-eval original.csv
get beemo toloka/beemo data/train-00000-of-00001.parquet
for f in ai_generated_2026-09-29 human_literature_publicdomain human_pmc_ccby_nonanglophone human_wikipedia_pre2022; do
  get textsight textsightai/ai-text-detection-benchmark-2026 "data/$f.jsonl"
done
get wag wasitaigeneratedcom/ai-detector-benchmark-2026-09 data/benchmark.parquet
# --- RAID (MIT) ---
# The full train.csv is 11 GB, so it is streamed through sample_raid.py and
# only the ~1% of rows prepare.py uses (about 85 MB) is saved.
raid="$ROOT/raid/sampled.csv"
if [ -f "$raid.done" ]; then echo "have $raid"; else
  mkdir -p "$ROOT/raid"
  echo "get  liamdugan/raid/train.csv (streamed, sampled)"
  curl -fsSL --retry 5 --retry-delay 5 "$HF/liamdugan/raid/resolve/main/train.csv" \
    | python3 -I "$(dirname "$0")/sample_raid.py" "$raid"
  touch "$raid.done"
fi
echo ALL DONE
