# AI Text Scorer

An open-source detector for AI-generated English text that runs entirely in your browser. 

> **A score is not proof.** This tool misses much AI text and sometimes flags human writing. Do not use it as the sole basis for accusing, grading or penalizing anyone.

## What you get

It's written for people checking their own writing, especially students worried about being wrongly flagged. The result is presented as one model's reading of your text, never as a finding about who wrote it.

- A verdict written as a sentence, such as "At 98, this reads like AI writing.", with a three-way call: likely AI, likely human, or inconclusive (no verdict below 50 words)
- For "likely AI" and inconclusive results, how many of 100 human-written texts in testing scored at least as high, drawn as dots
- Your text with each passage highlighted by how strongly it leans AI, with its score and plain reasons in the margin, such as "The sentences are all about the same length."
- A short note on what a detector score can and can't tell anyone
- A detailed view, remembered between visits, with the signals that moved the score and every measurement plotted against the typical human and AI ranges
- Measured accuracy shown in the app, including where it does badly
- Dark mode by default, with a light mode that is remembered; desktop and mobile layouts

## How good is it?

The tool is tuned to avoid wrongly flagging people first, and to catch AI text second. Its "likely AI" bar must keep false alarms near 1% not only on familiar data but also on outside benchmarks, so it often answers "inconclusive" instead of guessing.

Share of AI text confidently identified, and share of human text wrongly flagged (95% range in brackets):

| Tested on | Core: caught / false alarms | Enhanced: caught / false alarms |
|---|--:|--:|
| Held-out documents from familiar sources | 62% / 0.8% (0.6–1.0) | 74% / 0.4% (0.3–0.6) |
| AI models never seen in training | 59% / 0.7% (0.4–1.0) | 69% / 0.4% (0.2–0.6) |
| A writing domain never seen | 58% / 0.7% (0.2–2.0) | 76% / **2.9%** (1.7–4.9) |
| External 2026 benchmark | 31% / 1.5% (0.5–4.4) | 29% / 1.0% (0.3–3.6) |
| Same benchmark, "humanizer" tools applied | 14% | 14% |

Outside benchmarks are split in half: one half helped set the thresholds, and only the other half is reported here. Against the newest models, and especially humanized text, it misses most AI text. False alarms on outside data are measured on a few hundred human documents at most, so treat them as rough. For human-written technical documentation the sample is only 21 documents: none were flagged by core and 1 by enhanced, but rates up to about 15–23% cannot be ruled out. Details: [docs/EVALUATION.md](docs/EVALUATION.md).

## Size and speed

The [hosted version](https://bloomy52.github.io/ai-text-scorer/) always uses the enhanced model. When you run it yourself, enhanced is a toggle.

| | Core (default) | Enhanced (opt-in) |
|---|---|---|
| Download | 899 KB (637 KB gzipped) | about 14 MB more |
| 1,000 words (Chrome, Apple M5 Pro) | about 15 ms | 510 ms |

## Using the tool

Use it in your browser at [bloomy52.github.io/ai-text-scorer](https://bloomy52.github.io/ai-text-scorer/), or [host it yourself](#run-it). It works offline after the first load.

Paste your text and choose **Analyse** (or press Ctrl+Enter / Cmd+Enter). With an empty text box you can try a human or AI sample instead. On the result page, **Edit text** takes you back to your text and **Check new text** starts over.

There is deliberately no button to save or export the result: a detector score isn't evidence of who wrote something, and the page shouldn't look like a document to hand in as proof. The PDF export still exists in the code; build with `VITE_SHOW_EXPORT=true` to show its button.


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
src/              UI (main.ts, render.ts, style.css) and Web Worker
src/fonts/        self-hosted Schibsted Grotesk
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

The interface uses [Schibsted Grotesk](https://github.com/schibsted/schibsted-grotesk), licensed under the [SIL Open Font License 1.1](public/fonts/SchibstedGrotesk-OFL.txt).
