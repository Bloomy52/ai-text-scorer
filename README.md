# AI Text Scorer

An open-source detector for AI-generated English text that runs entirely in your browser. No server, no API keys, and your text never leaves your device.

> **A score is not proof.** This tool misses much AI text and sometimes flags human writing. Do not use it as the sole basis for accusing, grading or penalising anyone.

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
| Held-out documents from familiar sources | 73% / 1.3% | 83% / 0.8% |
| AI models never seen in training | 70% / 1.3% | 80% / 0.8% |
| A writing domain never seen | 69% / 2.4% | 85% / 3.3% |
| External 2026 benchmark | 41% / **7.4%** | 40% / **5.8%** |
| Same benchmark, "humanizer" tools applied | 25% | 25% |

Against the newest models in unfamiliar genres it misses most AI text. It also flagged about **15–23% of human-written technical documentation** as AI in a small sample. Details: [docs/EVALUATION.md](docs/EVALUATION.md).

## Size and speed

| | Core (default) | Enhanced (opt-in) |
|---|---|---|
| Download | 842 KB (590 KB gzipped) | about 14 MB more |
| 1,000 words (Chrome, Apple M5 Pro) | 9 ms | 510 ms |

## Run it

Requires Node 24 or newer.

```bash
npm install
npm run dev        # http://localhost:5173
npm test
npm run bench      # latency and memory
npm run build      # static site in dist/
```

## Deploy to GitHub Pages

1. Push the repository to GitHub with `main` as the default branch.
2. In **Settings → Pages**, set **Source** to **GitHub Actions**.
3. Push to `main`. The workflow in `.github/workflows/deploy.yml` tests, builds and publishes.

Asset paths are relative, so it works at `https://<user>.github.io/<repo>/`. The model files in `public/model/` are committed to the repository (about 15 MB; no Git LFS needed).

## Retrain

```bash
./training/run.sh
```

Downloads the public datasets (about 15 GB), trains every candidate, exports the models and regenerates the evaluation report. Roughly 40 minutes on an Apple M5 Pro. The script collects the commands used to build the shipped models, but has not been run end to end in one pass.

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

Project code and original contributions are under the [MIT license](LICENSE). The enhanced weights are fine-tuned and quantized from Google’s ELECTRA-small discriminator, distributed with the [Apache 2.0 license](public/model/enhanced/LICENSE-APACHE-2.0.txt). See [data sources and attributions](docs/DATA.md).
