# To CoT or not to CoT? A small replication (CSC 569 paper presentation)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/faresalotaibi888-gif/csc569-cot-paper-demo/blob/main/CoT_Paper_Demo.ipynb)

Demo for the CSC 569 paper presentation on:

> Sprague et al., **To CoT or not to CoT? Chain-of-thought helps mainly on math and symbolic reasoning**, ICLR 2025.
> [arXiv 2409.12183](https://arxiv.org/abs/2409.12183)

The paper claims that chain of thought (CoT) clearly helps on math and symbolic problems, and adds little or
nothing elsewhere. This notebook tests both halves of that claim on a 2026 model (`gemini-3.5-flash-lite`, free tier).

| Part | Test | Data |
|---|---|---|
| A | Direct answer vs CoT, by subject type and by whether "=" appears | 100 MMLU questions (50 math-heavy, 50 humanities) |
| B | Planning vs execution: direct vs CoT vs "write Python and run it" | 30 GSM8K problems |
| C | Direct vs CoT inside my [NCA compliance assistant](https://github.com/faresalotaibi888-gif/csc569-nca-compliance-assistant) | Its 10 normal test questions |
| D | Live Gradio demo: any question, three modes, with the prompt and token cost shown | |

Every call also records the model's **hidden thinking tokens**: Gemini 3 models cannot switch thinking off
completely, so the notebook uses the lowest level (`MINIMAL`) and reports how direct "direct" really was.

## How to run

1. Click **Open in Colab** above.
2. In Colab, open the key icon in the left sidebar and add the secrets:
   - `GEMINI_API_KEY`: your Gemini API key
   - `GITHUB_TOKEN` (optional): a fine-grained token with Contents read and write on this repo, so results and the
     answer cache are saved here after each part
3. Runtime > Run all. The first run makes about 315 model calls (about 30 minutes on the free tier). If it stops on
   the daily quota, run it again the next day: it resumes from the cache. Later runs replay from the cache in seconds.

## Repository contents

- `CoT_Paper_Demo.ipynb`: the notebook (built from `tools/nb_source.py` with `tools/build_nb.py`)
- `tools/test_nb.py`: offline test with a stub model and stub data
- `results/`: answer cache, per-run results and figures (written by the notebook)

Part C reuses the NCA project's document parsing, retriever and test questions directly from its public repo,
without copying or changing that project.
