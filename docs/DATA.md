# Data

No dataset text is redistributed in this repository. `training/scripts/download.sh` fetches it from Hugging Face. The shipped files in `public/model/` are weights and aggregate statistics derived from the training sources.

## Used for training

| Dataset | Licence | What it contributes |
|---|---|---|
| [RAID](https://huggingface.co/datasets/liamdugan/raid) (Dugan et al., ACL 2024) | MIT | 11 generators (GPT-2 to GPT-4, Llama 2, Mistral, MPT, Cohere) across abstracts, books, news, poetry, recipes, Reddit, Wikipedia; plus adversarial variants. The *reviews* domain is held out. |
| [MAGE](https://huggingface.co/datasets/yaful/MAGE) (Li et al., ACL 2024) | Apache-2.0 | 27 generators; opinion, Q&A, news, story and scientific writing. |
| [LMArena human preference 140k](https://huggingface.co/datasets/lmarena-ai/arena-human-preference-140k) | CC BY 4.0 | Responses from 2025 models (GPT-4.1, o3, Gemini 2.5, Qwen 3, DeepSeek, Llama 4, Mistral and others). All Claude, Grok and Kimi responses are held out. |
| [HAP-E-2](https://huggingface.co/datasets/browndw/human-ai-parallel-corpus-2) (Reinhart et al.) | MIT | Humans and LLMs (GPT-5-mini, GPT-4o, Llama 3, Gemma 2) continuing the same seed text in six genres. Claude is held out. |
| [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb), 2013–2019 crawls | ODC-By | Human web writing that predates modern LLMs. A host-disjoint slice builds the reference language model. |

The enhanced model starts from [google/electra-small-discriminator](https://huggingface.co/google/electra-small-discriminator) (Apache-2.0).

## Used only for evaluation

| Dataset | Licence | Role |
|---|---|---|
| [HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) (ELI5 portion excluded because it overlaps MAGE) | CC BY-SA 4.0 | Unseen source |
| [TextSight 2026](https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026) | CC BY-SA 4.0 | 2026 models; pre-2022 human text including non-native academic writing |
| [WasItAIGenerated 2026-09](https://huggingface.co/datasets/wasitaigeneratedcom/ai-detector-benchmark-2026-09) | per row (AI text CC BY 4.0) | 2026 models, paraphrasers, humanizers; essays, learner English, speeches, documentation |
| [APT-Eval](https://huggingface.co/datasets/smksaha/apt-eval) | MIT | Human text polished by AI to varying degrees |
| [Beemo](https://huggingface.co/datasets/toloka/beemo) | MIT | AI text edited by humans and by other models |

Both 2026 benchmarks are published by companies that sell detection software. The second notes that its AI texts come from generators its own detector was trained on; that does not advantage this project, but treat the sets as small, third-party samples rather than ground truth about "2026 AI text".

## Shortcut controls

A detector can score well by learning where a text came from instead of who wrote it. Countermeasures:

- **Normalisation** (`src/engine/normalize.ts`) strips markdown, unifies quotes and dashes, and undoes tokenizer artefacts such as `do n't` that mark some datasets.
- **Random cropping** to log-uniform lengths in both classes, so length carries no label.
- **Parallel data** (HAP-E), where genre and topic are identical across classes. Adding it was the single largest improvement in out-of-distribution accuracy (see [EVALUATION.md](EVALUATION.md)).

These reduce shortcuts; they do not eliminate them.

## Known gaps

- English only.
- Little human writing from after 2022, so the model has not seen how human style may have shifted since.
- Little technical documentation, legal text, email or social media. Technical documentation shows a high false-positive rate.
- Demographic attributes of authors are unknown for nearly all data, so fairness across groups cannot be established. Non-native writing was only checked on small samples.

## Attribution

LMArena data © LMArena, CC BY 4.0. FineWeb © Hugging Face, ODC-By. Please cite the dataset authors if you build on this work.
