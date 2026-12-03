# Can your machine run this?

Short answer for an M3 MacBook Air with 16 GB: **no, not the model itself — but
yes to everything else.** Details and numbers below.

Check your own machine any time:

```bash
python scripts/check_env.py
```

## The numbers

CellGemma's weights, as published on Hugging Face:

| File | Size |
|---|---|
| `model-00001-of-00003.safetensors` | 4.95 GB |
| `model-00002-of-00003.safetensors` | 6.07 GB |
| `model-00003-of-00003.safetensors` | 4.44 GB |
| **weights total** | **15.46 GB** |
| tokenizer, example cells, gene sentences | 0.14 GB |
| **download total** | **15.6 GB** |

Google states the model needs **about 18 GB of GPU memory** at full precision.
The weights are 15.46 GB; the rest goes to the KV cache and working memory
during generation, which is not small here because our prompts are over a
thousand gene names long.

## Why 16 GB is not enough

An M3 Air has 17.2 GB of *unified* memory — the CPU, the GPU and macOS all
share one pool. Realistically about 12–13 GB is available to a process.
15.46 GB of weights do not fit in 12.9 GB. You would hit heavy swapping at
best and an out-of-memory crash more likely.

Disk is also tight: with ~28 GB free, a 15.6 GB download leaves ~12 GB.

## What about 4-bit?

Compressing the weights to 4 bits would shrink them to roughly 5 GB, which fits.
Three reasons not to rely on it:

1. **Google documents 4-bit for demos only** and explicitly has not benchmarked
   its accuracy.
2. CellGemma's published accuracy is already modest (correlations ~0.15–0.6).
   Compression noise on top of that is noise on noise.
3. On Apple Silicon the usual 4-bit library (`bitsandbytes`) has no working
   path, and nobody has published an MLX or GGUF conversion of CellGemma.

The `--load-in-4bit` flag exists in `scripts/phase0_calibration.py` for a
16 GB *NVIDIA* card, and it prints a warning. Don't publish numbers from it.

## What to do instead

### Generation → cloud GPU

Google ships an official Colab notebook:
`colab.research.google.com/github/google-gemma/docs/blob/main/docs/notebooks/cellgemma-inference.ipynb`

There is also a hosted demo at `huggingface.co/spaces/google/cellgemma`, useful
for getting a feel for the input format without any setup.

This project's own Colab entry point is
[`notebooks/CellGemma_Composite_Lymphoma.ipynb`](../notebooks/CellGemma_Composite_Lymphoma.ipynb).
It is **self-contained** - it carries the library inside it, so it needs no git remote -
and covers the hypothesis (with interactive figures), Phase 0 calibration, the drug arm,
the interferon arm, and a plain-language findings report. Pick an A100 or L4 runtime; a T4 (16 GB) only works in 4-bit.

### Everything else → your laptop, comfortably

| Task | Runs locally? |
|---|---|
| Preprocessing single-cell data, pseudobulking | Yes |
| Building prompts, checking the layout | Yes |
| Parsing model output, decoding to numbers | Yes |
| Theme scoring, null models, statistics | Yes |
| Comparing the two cell populations | Yes |
| **Retraining a decoder** (Phase 2) | Yes — they are 12 kB networks |
| Figures, tables, write-up | Yes |
| **Generating predictions** | **No — needs a GPU** |

So the workflow is: build and test locally, generate in the cloud, analyse
locally. The `MockRunner` exists exactly for this — it fakes the model's output
shape so you can develop and test the full pipeline offline:

```bash
python scripts/dry_run.py
```

That runs the complete analysis end to end with a fake model and writes output
files stamped `MOCK`, so a fake run can never be mistaken for a real one.

## Installing

Laptop (development, analysis, dry runs):

```bash
pip install -r requirements.txt
```

Cloud GPU (adds the model libraries):

```bash
pip install -r requirements-model.txt
```
