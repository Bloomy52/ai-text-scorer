#!/usr/bin/env bash
# Reproduce every model file in public/model/ from public datasets.
# Needs Node >= 24, uv, ~5 GB of free disk while it runs. Takes roughly
# 40 minutes on an Apple M5 Pro. (LightGBM on macOS may need `brew install libomp`.)
#
# Everything it downloads or builds stays inside training/ and is deleted at
# the end, except the small result files in artifacts/ (about 1 MB).
# Set KEEP=1 to keep it all for debugging or re-running single steps.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME="$PWD/.hf-cache"     # model weights, removed by the cleanup below

[ -d .venv ] || uv venv --python 3.12 .venv
uv pip install --no-cache --python .venv/bin/python -r requirements.txt
py() { .venv/bin/python -W ignore "$@"; }
extract() {
  rm -rf artifacts/features
  local pids=() failed=0 i pid
  for i in $(seq 0 11); do
    node scripts/extract.ts "$i" 12 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  return "$failed"
}

./scripts/download.sh
[ -f data/fineweb/sample.parquet ] || py -I scripts/fetch_fineweb.py
mkdir -p artifacts/scores ../public/model

py -I scripts/prepare.py            # corpus with leakage-safe splits
[ "${KEEP:-}" = 1 ] || rm -rf data  # raw downloads are only read by prepare.py
node scripts/build_reflm.ts         # reference language model
extract                             # features, using the browser's own code
node scripts/export_normalized.ts

py -I scripts/compare.py            # classical candidates
py -I scripts/zeroshot.py           # zero-shot compact-LM candidates
py scripts/neural.py bert-tiny      # neural candidates
py scripts/neural.py charcnn
py scripts/neural.py electra-small --epochs 1

py -I scripts/export_core.py        # -> public/model/{ngram,trees}.bin, core.json
py -I scripts/export_neural.py electra-small   # -> public/model/enhanced/
node scripts/check_tokenizer.ts
node scripts/evaluate.ts            # score with the shipped TypeScript engine
py -I scripts/calibrate.py electra-small

# The round-1 ablation (training without HAP-E) is a recorded result; reuse it.
mkdir -p artifacts/round1
cp ../docs/results/compare_round1.json artifacts/round1/compare.json 2>/dev/null || true
py -I scripts/report.py             # -> docs/EVALUATION.md

if [ "${KEEP:-}" != 1 ]; then
  rm -rf .venv .hf-cache data artifacts/features artifacts/neural artifacts/scores \
         artifacts/corpus.jsonl artifacts/normalized.jsonl
  echo "Cleaned up; kept the result files in training/artifacts/."
fi
