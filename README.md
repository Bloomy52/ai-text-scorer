# AI Text Scorer

An open-source detector for AI-generated English text that runs entirely in your browser. 

> **A score is not proof.** This tool misses much AI text and sometimes flags human writing. Do not use it as the sole basis for accusing, grading or penalizing anyone.

## What you get

- An overall score with a three-way verdict: likely AI, likely human, or inconclusive
- Passage-level highlighting
- The signals that moved the score, and linguistic metrics compared with typical human and AI ranges
- Measured accuracy shown in the app, including where it does badly
- Light and dark mode, desktop and mobile layouts

## How good is it?

Share of AI text confidently identified, and share of human text wrongly flagged:

| Tested on | Core: caught / false alarms | Enhanced: caught / false alarms |
|---|--:|--:|
| Held-out documents from familiar sources | 68% / 1.3% | 80% / 0.9% |
| AI models never seen in training | 64% / 1.3% | 75% / 0.9% |
| A writing domain never seen | 64% / 2.7% | 82% / 6.5% |
| External 2026 benchmark | 41% / **7.1%** | 41% / **6.3%** |
| Same benchmark, "humanizer" tools applied | 25% | 27% |

Against the newest models in unfamiliar genres it misses most AI text. It also flagged about **17–19% of human-written technical documentation** as AI in a small sample. Details: [docs/EVALUATION.md](docs/EVALUATION.md).

## Size and speed

The [hosted version](https://bloomy52.github.io/ai-text-scorer/) always uses the enhanced model. When you run it yourself, enhanced is a toggle.

| | Core (default) | Enhanced (opt-in) |
|---|---|---|
| Download | 842 KB (590 KB gzipped) | about 14 MB more |
| 1,000 words (Chrome, Apple M5 Pro) | 9 ms | 510 ms |

## Using the tool
You can use the tool in your browser on GitHub Pages as (https://bloomy52.github.io/ai-text-scorer/) or [host it yourself](#run-it). It works offline after the first load.


## Run it

Requires Node 24 or newer.

```bash
npm install
npm run dev        # http://localhost:5173
npm test
npm run bench      # latency and memory
npm run build      # static site in dist/
```

## Retrain

```bash
./training/run.sh
```

Downloads the public datasets (about 15 GB), trains every candidate, exports the models and regenerates the evaluation report. Roughly 40 minutes on an Apple M5 Pro. The full pipeline was verified with cached datasets.

## Layout

```
src/engine/       detection engine (shared by browser and training)
src/              UI and Web Worker
public/model/     trained weights
training/         data preparation, training, evaluation
tests/            unit tests and benchmark
docs/             architecture, data, evaluation
```

## Documentation

- [Architecture and trade-offs](docs/ARCHITECTURE.md): every approach tried and why it was kept or dropped
- [Data and licences](docs/DATA.md)
- [Evaluation](docs/EVALUATION.md)

## Licence
This project is licensed under the MIT License. See the [LICENSE](LICENSE) for full details.

The enhanced weights are fine-tuned and quantized from Google’s ELECTRA-small discriminator, distributed with the [Apache 2.0 license](public/model/enhanced/LICENSE-APACHE-2.0.txt). See [data sources and attributions](docs/DATA.md).
