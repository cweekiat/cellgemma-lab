# cellgamma — a CellGemma bench for composite PMBCL + NScHL lymphoma

A small, tested research pipeline around Google's **CellGemma**, set up to ask
one question:

> In a tumour containing two different kinds of lymphoma cell side by side, do
> the two react differently to the same chemotherapy drug or the same immune
> signal?

**📄 [Read the project page](https://cweekiat.github.io/cellgemma-lab/)** — what this
project is and why it matters, written for readers with no medical background.

New to the code? Start with **[docs/01-what-this-is.md](docs/01-what-this-is.md)**.

> **Research use only.** CellGemma is, in Google's words, *"intended strictly
> for research purposes and must not be used for clinical diagnosis, patient
> care, or medical decision-making."* Nothing produced here is evidence about
> any patient. It generates hypotheses to test in a laboratory.

---

## Start here

```bash
pip install -r requirements.txt

python scripts/check_env.py     # can this machine run the model? (honest answer)
python scripts/dry_run.py       # full pipeline, fake model, no GPU needed
python -m pytest tests/ -q      # 55 tests, no network, no model
```

`dry_run.py` exercises everything — prompt construction, repeated sampling,
decoding, theme scoring with a chance comparison, and the two-population
comparison — using a fake model. Output files are stamped `MOCK` so they can
never be mistaken for real results.

## Can a 16 GB MacBook Air run CellGemma?

**No — not the model.** Weights are **15.46 GB**; Google states **~18 GB** of
GPU memory. An M3 Air has 17.2 GB *shared* with macOS, leaving ~12.9 GB. 4-bit
would fit numerically but Google documents it for demos only and hasn't
benchmarked its accuracy — a bad trade for a model whose published correlations
are 0.15–0.6, and `bitsandbytes` has no working Apple Silicon path anyway.

**Everything else runs locally and comfortably:** preprocessing, prompt
building, parsing, scoring, statistics, decoder retraining (the decoders are
12 kB networks), figures. Only generation needs a GPU — use
[`notebooks/CellGemma_Composite_Lymphoma.ipynb`](notebooks/CellGemma_Composite_Lymphoma.ipynb),
which is self-contained: upload it to Colab, pick an A100/L4 runtime, run top to bottom.

Details: [docs/02-where-to-run.md](docs/02-where-to-run.md).

## Layout

```
src/cglab/
  prompts.py       the fixed text layout CellGemma requires, made hard to break
  baselines.py     starting profiles: shipped examples, or your own pseudobulk
  reconstruct.py   parse "+GENE/-GENE" output; decode to numbers
  decoder.py       Google's ExpressionDecoder + which one suits which job
  runner.py        the real model, and a mock for offline development
  genesets.py      the five biological themes, and genes worth naming
  celllines.py     Phase 1: public lymphoma lines -> two starting profiles
  train_decoder.py Phase 2: fit a decoder for an assay Google did not cover
  scoring.py       theme scores with activity-matched null models
  panel.py         what we test: EPOCH drugs, cytokines, knockdown pairs
  experiment.py    orchestration and provenance-stamped output
  hub.py           Hugging Face file loading

scripts/
  check_env.py                hardware verdict with real numbers
  dry_run.py                  whole pipeline, no GPU
  fetch_smiles.py             resolve drug structures from PubChem (already run)
  phase0_calibration.py       does the model recover known biology? [GPU]
  phase1_cell_line_baselines.py  build both profiles from public data [laptop]
  train_lymphnode_decoder.py  Phase 2: fit a decoder on matched data [laptop]
  phase3_two_populations.py   the actual comparison [GPU]
  build_colab_notebook.py     regenerate the Colab notebook from this library

notebooks/
  CellGemma_Composite_Lymphoma.ipynb   self-contained Colab study: hypothesis,
                                       interactive figures, calibration, both
                                       arms, findings report

docs/   01 plain English · 02 hardware · 03 research plan · 04 reading output
tests/  55 offline tests
data/   cached drug structures
results/ timestamped run outputs
```

## The plan

| Phase | What | Where |
|---|---|---|
| **0** | Calibration — does it recover known drug biology? | GPU |
| **1** | Build the two profiles from public cell lines | laptop |
| **2** | Retrain a decoder for lymph-node tissue | laptop |
| **3** | EPOCH drugs, each separately, both populations | GPU |
| **4** | Interferon-gamma and other immune signals | GPU |
| **5** | Two-gene combinations | GPU |

Full detail, including the pass/fail criteria written before any results exist:
[docs/03-research-plan.md](docs/03-research-plan.md).

## Six design decisions worth knowing

**1. Antibodies are excluded, loudly.** Rituximab (the "R") and nivolumab are
large proteins with no small-molecule structure and were absent from CellGemma's
training data. They are recorded in `cglab.panel.EXCLUDED_AGENTS` with reasons,
so they appear as a stated limitation, not a quiet gap. Nivolumab's biology is
approached indirectly, through interferon-gamma — the signal that PD-1 blockade
ultimately works through.

**2. Prodrugs are converted.** Prednisone and cyclophosphamide do nothing until
the liver activates them, and there is no liver in a cell-culture screen. We
simulate prednisolone and 4-hydroxycyclophosphamide. Structures come from
PubChem via `scripts/fetch_smiles.py`, not typed by hand.

**3. Every question is asked many times.** Google's recommended settings sample
randomly, so one answer is one coin flip. Default is 20 repeats, and
run-to-run agreement is reported as a gate on everything else.

**4. Every theme score has a null.** Pick any 20 genes and their average change
will look like something. Each theme is compared against 2,000 random,
activity-matched gene sets. A score without its null is not a result.

**5. Decoders are never mixed.** Each decoder was fitted to one kind of
experiment and their outputs are on different scales. `reconstruct()` refuses a
mismatched decoder, and drug and cytokine arms are reported separately.

**6. A retrained decoder has two bars to clear.** Phase 2 fits a decoder for
lymph-node tissue, which Google ships none for. It counts as usable only if it
beats the trivial predictor (the one that ignores CellGemma entirely) by
**≥ 0.02 mean correlation** *and* wins on **≥ 60% of held-out perturbations** —
so neither a rounding-error gain nor one lucky experiment can pass. Splits are
by perturbation, never by gene. Failing is a reportable finding, not a bug.

A decoder that clears both bars still has to *fit*. `choose_decoder()` also
checks that it covers the genes the run actually needs; below 80% overlap it was
fitted on a different gene universe and is refused with that reason in writing.
Whichever decoder wins, the decision travels: a printed banner, a
`decoder_provenance` column on every result row, and the held-out numbers in the
run manifest. "We used a decoder we trained ourselves" can never be an
undocumented detail.

## Where the starting profiles come from

Both arms need a profile of untreated cells for each half of the tumour. The
obvious route — sequence a patient's tumour — hits the hardest practical
problem in Hodgkin research: **the cancer cells are under 1–2% of the tumour**,
they are fragile, and standard single-cell sequencing destroys most of them.

So Phase 1 goes around it, using public cell lines derived from these cancers —
pure populations of exactly the cells that are hard to collect, needing no
patient material and no ethics approval:

| Group | Lines | Subtype |
|---|---|---|
| PMBCL | KARPAS-1106P, U-2940, MedB-1 | primary mediastinal B-cell lymphoma |
| Hodgkin | L-428, HDLM-2, SUP-HD1, L-540 | **nodular sclerosis** |
| *(other cHL)* | L-1236, KM-H2 | not NScHL — excluded by `--nodular-sclerosis-only` |

```bash
python scripts/phase1_cell_line_baselines.py --demo   # see the output shape, no data
```

Two things it enforces. **The bulk profiles go through the same `normalise()` as
single-cell data**, so a bulk profile and a pseudobulk profile land on one scale
instead of nearly one (there is a test pinning that they agree exactly). And
**the 9p24.1 check runs before any GPU time**: `JAK2`, `CD274` and `PDCD1LG2`
must be switched on, because that shared lesion is the study's premise. If PD-L1
reads as silent in a tumour typed at 100% PD-L1, the data is wrong and every
number downstream is wasted.

Your real sample size is the **number of cell lines**, not the number of genes.
The script writes one profile per line as well as the group average, because the
spread across lines is the only error bar bulk data gives you.

## A bug the dry run caught

Worth repeating because it is easy to hit and invisible when you do.

CellGemma's predicted change from untreated cells includes a **dataset-wide
average shift** — a fixed per-gene constant, identical for every condition run
with the same decoder. Compare two conditions with that included and you are
partly comparing a constant to itself.

In the dry run, with a deliberately *random* model that should show no agreement
at all, the two populations appeared to agree at Spearman **+0.96**, and 2 of 10
themes looked significant. Scoring the perturbation-specific part instead
dropped agreement to **+0.16** and significant themes to **0 of 10** — which is
what a random model should produce.

So `metric="residual"` is the default everywhere, `metric` is recorded in every
output file, and `docs/04-reading-the-output.md` explains when each is correct.

## What this does not do

- No diagnosis, prognosis, treatment-response or survival prediction.
- No claim that predicted divergence means relapse risk — the model has no
  training signal connecting gene shifts to which cells survive.
- No single combined "win" score; the output is a five-theme vector, because
  collapsing it hides what you are looking for.
- No patient data is required. The whole study can run on public cell-line and
  reference profiles, which is the recommended starting point.

## Sources

- CellGemma inference guide — https://gemma.ai/models/cellgemma/inference/
- Model card and weights — https://huggingface.co/google/cellgemma-e4b
- Hosted demo — https://huggingface.co/spaces/google/cellgemma
- Drug structures — PubChem PUG-REST
