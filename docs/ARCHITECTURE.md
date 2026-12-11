# Architecture and design decisions

## Summary

```
                      ┌──────────────────────── Web Worker ────────────────────────┐
 text ──▶ normalise ──┬─▶ hashed n-grams ──▶ linear model ──┐                     │
                      │   (char 3–5, word 1–2; 2^18 int8)   ├─▶ boosted trees ──┐ │
                      ├─▶ 86 linguistic features ───────────┘                   ├─┼─▶ calibration ─▶ verdict
                      │   (incl. predictability vs. a 256 KB reference LM)      │ │     (3-way)
                      └─▶ ELECTRA-small, int8  (opt-in, "enhanced") ────────────┘ │
                      └────────────────────────────────────────────────────────────┘
```

| | Core (default) | Enhanced (opt-in) |
|---|---|---|
| Download | 842 KB uncompressed, 590 KB gzipped (whole site) | + about 14 MB compressed (model + ONNX runtime) |
| 1,000 words, Chrome on Apple M5 Pro | **about 15 ms** (9 ms before passage reasons) | **510 ms** |
| AUC, held-out test | 0.968 | 0.986 |
| AI caught at the shipped threshold | 62% | 74% |
| Human text wrongly flagged | 0.8% | 0.4% |

Full accuracy results, including the much weaker numbers on 2026 external benchmarks, are in [EVALUATION.md](EVALUATION.md).

## Candidates considered

Every candidate in this table was built and measured on the same splits, except where noted. AUC columns: validation / unseen domain / external 2026 benchmark (WasItAIGenerated, raw AI).

| Approach | Val | Unseen domain | 2026 | Size | Latency, 1,000 words | Decision |
|---|--:|--:|--:|--:|--:|---|
| Stylometry + information theory, linear | 0.84 | 0.85 | 0.80 | 2 KB + 256 KB LM | ~3 ms | Features kept, linear model too weak |
| Same features, boosted trees | 0.95 | 0.92 | 0.73 | 317 KB + 256 KB LM | ~3 ms | **Part of core** |
| Compression (zlib with per-class dictionaries) | 0.72 | 0.72 | 0.70 | 512 KB | 1 ms per document ¹ | Rejected: weak. LZ complexity survives as one feature |
| N-gram language-model likelihood ratio (naive Bayes) | 0.75 | 0.75 | 0.84 | 256 KB | ~1 ms | Rejected: transfers well to 2026 data but poor elsewhere |
| Hashed n-gram logistic regression | 0.93 | 0.90 | 0.78 | 256 KB | ~1 ms | **Part of core** |
| **Hybrid: n-gram score + features → trees** | **0.97** | **0.93** | 0.74 | **790 KB** | **9 ms** | **Selected core** |
| Hybrid with a linear combiner | 0.94 | 0.91 | 0.78 | 520 KB | not measured | Close, and better on 2026 data; lost on validation |
| Byte-level CNN, trained from scratch | 0.91 | 0.80 | 0.57 | ~0.3 MB | not measured | Rejected: learned dataset style, fails to transfer |
| BERT-tiny fine-tuned (4.4M params) | 0.95 | 0.89 | 0.74 | 4.5 MB | ~40 ms ² | Runner-up for enhanced |
| **ELECTRA-small fine-tuned (13.5M params)** | **0.98** | **0.96** | 0.78 | **14 MB** | ~500 ms ² | **Selected for enhanced** |
| distilGPT-2 perplexity, zero-shot ³ | 0.68 | 0.82 | 0.45 | ~80 MB | not measured in browser | Rejected |
| distilGPT-2 Fast-DetectGPT, zero-shot ³ | 0.68 | 0.82 | 0.47 | ~80 MB | not measured in browser | Rejected |

¹ Measured in Python on the evaluation documents (mostly a few hundred words). ² Blended with the core model, in WASM. ³ On a sample of up to 400 documents per class.

Neural rows show the model on its own. Memory: the core engine adds about 90 MB of resident memory in Node (mostly JavaScript heap during analysis; the weights are under 1 MB), and the enhanced model about 200 MB more. Browser memory was not measured directly.

Semantic repetition is covered by cheap proxies (content-word overlap between sentences, repeated phrases and openers). Embedding-based semantic similarity was not evaluated.

## Why these choices

**A hybrid, not one model.** The n-gram model sees *which* strings occur; the features see *how* the text is built (rhythm, predictability, vocabulary spread). Combining them raised validation AUC from 0.93 (n-grams) and 0.95 (features) to 0.97, and caught noticeably more at a 1% false-positive rate. The combiner is trained on out-of-fold n-gram scores so it does not over-trust the first stage.

**Compact LMs for zero-shot detection do not work any more.** distilGPT-2 perplexity is excellent on 2022-era ChatGPT (AUC 0.99) and a coin flip on 2026 models (0.45). Modern output is not especially predictable to a small old model. Larger LMs might do better but cannot be shipped to a browser.

**Small download by default, accuracy on request.** Insisting on under 1 MB for everything would have given up real quality: The enhanced model raises unseen-domain AUC from 0.941 to 0.966 and catches 18 more AI texts per 100 in that set. Its false-positive rate there is also higher: 2.9% against 0.7%. Making everyone download 14 MB would break the fast, light default. So both exist when self-hosting. The GitHub Pages build (`VITE_ENHANCED_ONLY=true`) always uses enhanced, trading the light download for accuracy.

**ELECTRA-small over BERT-tiny.** BERT-tiny is 3× smaller and over 10× faster, and would have met the 100 ms target in enhanced mode too. But it barely improved on the core model out of distribution, which makes it a poor reason to download anything. ELECTRA's gain is large, so enhanced mode accepts ~0.5 s per 1,000 words. The 100 ms target is met by the default engine.

**Table size 2^18.** 2^16 buckets (64 KB) loses about 0.01 AUC; 2^20 (1 MB) gains about 0.002.

**No WebAssembly for the core.** Plain TypeScript is already 10× inside the latency budget. WASM is used only through ONNX Runtime for the transformer.

**One feature extractor.** Training calls the same TypeScript the browser runs (via Node), so there is no Python re-implementation to drift. Scores from the two match to within 1e-7 at the 99th percentile. The transformer's tokenizer was checked against Hugging Face on 400 documents (all identical); its int8 inference differs slightly between runtimes (correlation 0.999).

## Verdicts and uncertainty

- Raw scores are mapped to probabilities by a logistic calibration that depends on text length, fitted on validation data with a 50/50 prior.
- Thresholds are set per length bucket so that both targets below hold on validation data **and** on the dev half of every outside benchmark (each benchmark weighted equally). The other half of each benchmark is used only for reporting. Wrongly flagging a person is the costlier mistake, so the tool accepts catching less AI text and answering "inconclusive" more often.
- **Likely AI** requires clearing a threshold that at most 1% of human texts exceed.
- **Likely human** requires falling below a threshold that at most 10% of AI texts reach (capped at 0.5).
- Everything between, anything under 50 words, and non-English text is **inconclusive**.

## Passage analysis

Text is scored in blocks of about 90 words by whichever model is active (AUC on mixed human/AI documents: 0.963 core, 0.989 enhanced). A long sentence can form its own passage. Highlights require at least two passages with at least 50 normalized words each.

## Explanations

Each factor is found by occlusion: the input is replaced with a neutral value and the change in score is measured. This explains the model, not the author. Correlated features share credit, so individual weights are approximate. In enhanced mode, explanations still describe the core model.

Each scored passage also gets a few plain-language reasons (`src/engine/reasons.ts`). Only inputs that have wording are probed. A reason states which side of the neutral value a measurement sits on, for example "The sentences are all about the same length." It is dropped when that side disagrees with the direction the occlusion found, so the wording never contradicts the push. This adds about 5 ms per 1,000 words to core analysis.

## How often human writing scores this high

`calibrate.py` also writes `public/model/human_rates.json`: for each engine and length bucket, the share of held-out human texts scoring at least each score from 0 to 100. There are two pools, familiar sources (the seen-source test split) and outside benchmarks (their test halves), so the result page can give a range such as "3 to 5 out of 100". Neither pool was used to fit anything.

## Privacy

Inference runs in a Web Worker. The production HTML restricts the document’s connections to its own origin. A URL-based worker needs its own CSP response header for equivalent browser enforcement. The worker fetches model assets from the same origin and keeps submitted text local. There is no analytics, storage or cookie. An end-to-end run in Chrome recorded only same-origin GET requests with no bodies.

## Not done

- Tested in desktop Chrome, including a 375 px mobile viewport. **Not tested on Firefox, Safari or physical phones**; expect phones to be several times slower than the figures above.
- WebGPU, which could make enhanced mode much faster, was not attempted. Multi-threaded WASM needs HTTP headers GitHub Pages cannot send.
- Hyperparameter search was minimal, and ELECTRA was trained for one epoch.
