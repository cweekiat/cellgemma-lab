# The research plan, in order

Five phases. The order matters: each one de-risks the next. Phase 0 is not
optional — it is how you find out whether anything downstream is worth doing.

---

## Phase 0 — Calibration: does the model recover biology we already know?

**Script:** `scripts/phase0_calibration.py`
**Needs:** a cloud GPU. About an hour.

Before trusting a model on a rare disease, check it on drugs whose effects are
textbook. Four positive controls (panobinostat, dexamethasone, bortezomib,
ruxolitinib) and two inert negative controls (sucrose, a plain alcohol).

The pass criteria are written into the script **before** any results exist:

1. Repeated runs agree with each other (Jaccard > 0.15 on top genes).
2. At least 3 of 4 positive controls move at least one theme significantly.
3. Negative controls move fewer themes than positive controls.

If this fails, stop. A pretty pipeline producing noise is worse than no
pipeline, because the output looks like a result.

---

## Phase 1 — Baselines: get the two cell populations

**No model needed.** This is data work.

You need a gene-activity profile for each population:

- PMBCL-like cancer cells
- NScHL (HRS) cancer cells
- tumour-infiltrating T-cells

### The hard problem, stated plainly

**HRS cells are extremely difficult to collect.** They are typically under 1–2%
of a Hodgkin tumour, they are large and fragile, and standard single-cell
sequencing destroys most of them. Published studies often recover only a
handful, or none at all. A "profile" built from eight cells is not
interpretable, and no amount of clever statistics downstream repairs that.

Three options, best first:

1. **Single-nucleus RNA-seq** instead of whole cells. Nuclei survive the
   process far better. If you are planning new sequencing, choose this.
2. **Enrich for HRS cells** before sequencing — CD30-based sorting, or
   microdissecting the regions where they sit.
3. **Use reference profiles instead.** Established cell lines standing in for
   each disease. You lose patient specificity, you gain a study that actually
   runs, is reproducible, and needs no patient material at all.

**Recommendation: do option 3 first.** It answers the scientific question —
"do these two diseases diverge in their drug response?" — and it can start
today. Add patient material later if and when it is available and consented.

### Option 3 is implemented

**Script:** [`scripts/phase1_cell_line_baselines.py`](../scripts/phase1_cell_line_baselines.py)
· **Module:** [`src/cglab/celllines.py`](../src/cglab/celllines.py)
· Also Part 6 of the Colab notebook.

| Group | Lines | Subtype as reported |
|---|---|---|
| PMBCL | KARPAS-1106P, U-2940, MedB-1 | primary mediastinal B-cell lymphoma |
| Hodgkin | L-428, HDLM-2, SUP-HD1, L-540 | classical Hodgkin, **nodular sclerosis** |
| *(other cHL)* | L-1236, KM-H2 | cHL but not NScHL |

KM-H2 is mixed-cellularity and L-1236's subtype is not consistently reported.
Both are labelled that way rather than quietly folded in; `--nodular-sclerosis-only`
drops them, which is the right call for this case.

```bash
# see the output shape with no data at all
python scripts/phase1_cell_line_baselines.py --demo

# the real thing: download both files yourself from depmap.org
python scripts/phase1_cell_line_baselines.py \
    --depmap-expression OmicsExpressionProteinCodingGenesTPMLogp1.csv \
    --depmap-model Model.csv --nodular-sclerosis-only

# or any matrix you already have
python scripts/phase1_cell_line_baselines.py \
    --matrix my_lines.csv --orientation genes-in-rows --scale tpm
```

Three traps it handles, each of which silently corrupts everything downstream:

- **DepMap ships log2(TPM + 1)**, despite the file being named "Logp1". Getting
  that transform wrong compresses every value. `to_tpm` takes the scale as an
  explicit argument and refuses one it does not recognise.
- **Group averaging happens in TPM space, not log space.** Averaging logs gives
  a geometric mean, which shrinks genes that are high in one line and off in
  another — exactly the genes that distinguish these two diseases.
- **Bulk and single-cell profiles must land on one scale.** Both routes go
  through the same `normalise()`: `counts/total x 10,000` then `log1p`, which
  for TPM is `TPM/100` then `log1p`. A test pins that the two agree exactly.

### The check that runs before any GPU time

PMBCL and cHL both carry extra copies of 9p24.1, holding `JAK2`, `CD274`
(PD-L1) and `PDCD1LG2`. That shared lesion is why a PD-1 drug is plausible for
both — it is the premise of the whole study. `qc_shared_lesion` verifies those
genes are switched on in the profiles you built, and the script exits non-zero
if they are not.

It is **not** a test of amplification — bulk expression cannot prove copy
number. It tests that the data is the data you think it is. If PD-L1 reads as
silent in a tumour typed at 100% PD-L1, something is wrong with the matrix, the
gene names or the scale, and every number downstream is wasted GPU time.

### Sample size, stated honestly

**Your n is the number of cell lines — three and four — not the number of
genes.** The script writes `per_line/<line>.npz` alongside the group profile
because bulk data cannot be bootstrapped over cells; the spread across
independent lines is the only error bar available. Run the arms over those too,
or a difference between groups has nothing to be compared against.

### What you give up

1. A cell line is not a patient. Decades in a flask select for cells that grow
   well in a flask.
2. There is no tumour microenvironment — no T-cells, no macrophages. For the
   immune arm this matters: you are asking what the *cancer cell* does when it
   sees interferon, not what the whole tumour does.
3. These are bulk measurements, not pooled single cells. The scales are
   matched; the assays are not. State it as a limitation.

### Processing order (not optional)

Pseudobulk → protein-coding genes only → library-size normalise → `log1p`.
This matches CellGemma's training. `cglab.baselines.from_counts` does it for you.

"Pseudobulk" = pool all cells of one type into one average profile. Individual
cells are too noisy, and the model was trained on pooled profiles.

To get an error bar, use `bootstrap_pseudobulk` — resample your cells with
replacement 20–50 times. Without this, a difference between two populations has
nothing to be compared against.

---

## Phase 2 — Build a decoder for lymph-node tissue

**Runs on your laptop.** This is the most publishable piece.

The decoder turns the model's ranked gene list into numbers, and **each decoder
only works for the kind of experiment it was fitted to.** Google ships twelve:

| Decoder | Fitted to |
|---|---|
| `tahoe`, `emeraldbay`, `sciplex` | drug screens in cancer cell lines |
| `l1000` | bulk assay — different normalisation, do not mix |
| `k562`, `rpe1`, `jurkat`, `hepg2` | gene-knockdown screens in those cell lines |
| `norman` | two-gene knockdowns in K562 |
| `parse`, `dong` | immune signals applied to blood immune cells |
| `tisch` | patient tumour samples — closest to tissue, weakest accuracy (0.28) |

**None of them is lymph-node tissue.** Google's own guidance for a new kind of
experiment is to retrain a decoder on a small amount of matched data. The
decoders are 12 kB MLPs; training one is minutes of laptop time.

**Implemented in [`src/cglab/train_decoder.py`](../src/cglab/train_decoder.py)**,
driven by [`scripts/train_lymphnode_decoder.py`](../scripts/train_lymphnode_decoder.py),
and as Part 7 of the Colab notebook, which runs end to end with no GPU.

```bash
# try the machinery with no data at all
python scripts/train_lymphnode_decoder.py --demo

# the negative control: a dataset with nothing to learn MUST fail the bars
python scripts/train_lymphnode_decoder.py --demo --rank-effect 0

# your own matched measurements
python scripts/train_lymphnode_decoder.py --data my_matched_data.npz
```

The `.npz` needs `ctrl`, `treated`, `genes`, `up`, `down` and `names` — see the
script's docstring. Both profile matrices must be processed identically
(pseudobulk → protein coding → library-size normalise → `log1p`). The script
exits 0 if the decoder cleared its bars and 1 if it did not, and writes
`evaluation.json` beside the decoder either way.

What you need per perturbation: the untreated profile, the measured treated
profile, and CellGemma's ranked gene list for it (one GPU pass each).

The pass bars, fixed in advance, both required:

- **improvement ≥ 0.02** in mean correlation over the mean-shift baseline — the
  trivial predictor that throws CellGemma's answer away
- **win rate ≥ 60%** of held-out perturbations — so one lucky experiment cannot
  carry the average

Split **by perturbation, never by gene**: splitting by gene puts the same
experiment on both sides and the score becomes meaningless. The average shift is
computed from training perturbations only, or it leaks the answer.

Report the result honestly — including if it turns out not to transfer. A clean
negative ("CellGemma's ranking carries nothing decodable for this assay") is a
real contribution to a field where negatives are under-reported.

### Using it in Phases 3–5

Hand the decoder and its evaluation to any arm:

```bash
python scripts/phase3_two_populations.py --arm drug \
    --retrained-decoder decoders/lymphnode \
    --retrained-eval decoders/lymphnode/evaluation.json
```

The arm does **not** take your word for it. `cglab.decoder.choose_decoder`
re-checks three things and falls back to the shipped decoder, with the reason
printed, if any fails:

1. an `evaluation.json` was supplied — an unevaluated decoder is refused
2. it cleared both bars above
3. it covers the genes this run needs (≥ 80% overlap when you supply your own
   baselines; 100% when using the shipped control cells, which need an average
   shift for every gene). Below that it was fitted on a different gene universe
   and is not a drop-in replacement.

Whichever decoder is used, the decision is recorded in three places: a banner
printed at the top of the run, a `decoder_provenance` column on **every** row of
`theme_scores.csv`, and the held-out numbers in `manifest.json`. If the
retrained decoder is used, quote its held-out Pearson and win rate wherever the
results appear.

---

## Phase 3 — The chemotherapy arm

**Script:** `scripts/phase3_two_populations.py --arm drug`
**Decoder:** `tahoe`

Each EPOCH component, separately, at three doses, on both populations.

### What gets simulated, and what doesn't

| Letter | Drug | Simulated as | Why |
|---|---|---|---|
| E | etoposide | etoposide | as given |
| P | prednisone | **prednisolone** | prednisone is a prodrug — inert until the liver converts it, and there is no liver in a dish |
| O | vincristine | vincristine | as given |
| C | cyclophosphamide | **4-hydroxycyclophosphamide** | same prodrug problem |
| H | doxorubicin | doxorubicin | as given |
| R | rituximab | **not simulated** | an antibody: no small-molecule structure, absent from training data |

Nivolumab is likewise not simulated. Both exclusions are recorded in
`cglab.panel.EXCLUDED_AGENTS` with their reasons, so they appear as a stated
limitation rather than a quiet omission.

**Dose:** use concentrations in the range the original screens used (we default
to 0.05 / 0.5 / 5 µM), **not** a patient's blood level. A blood concentration is
not a dish concentration.

**Also check** that each compound actually appears in the screen your decoder
came from before building a table around it.

---

## Phase 4 — The immune-signal arm (reported separately)

**Script:** `scripts/phase3_two_populations.py --arm cytokine`
**Decoder:** `parse` (or `dong`)

Interferon-gamma (`IFNG`), plus TNF, IL-4, IL-13, IL-21, IL-10.

**The primary question:** is the interferon circuit intact in both halves of the
tumour? That circuit is what PD-1 blockade ultimately depends on, so this arm is
the honest route to the nivolumab biology.

Read `CD274` (PD-L1) going **up** as evidence the circuit works. In a tumour
scoring 100% on PD-L1 and being treated with a PD-1 drug, high PD-L1 is the
marker of benefit, not a problem to fix.

**Why separately:** this arm uses a different decoder from Phase 3. Numbers from
two decoders are on two different scales and **must never be subtracted or put
in one ranking.** The code enforces this; see
`cglab.reconstruct.reconstruct`, which refuses mismatched decoders.

---

## Phase 5 — Two-gene combinations

**Script:** `scripts/phase3_two_populations.py --arm paired`
**Decoder:** `norman` (two-gene knockdowns, K562 cells)

The logic is always: hit the survival wiring *and* the immune-evasion wiring
together. Pairs in `cglab.genesets.KNOCKDOWN_PAIRS`:

`JAK2`+`CD274`, `JAK2`+`STAT6`, `SOCS1`+`STAT6`, `NFKBIA`+`BCL2L1`,
`TNFAIP3`+`BCL2L1`, `JAK2`+`BCL2L1`.

Two caveats to state in any write-up:

- The combinatorial decoder is fitted to K562 leukaemia cells, not lymphoma.
  Either accept that and present it as cell-line-level work, or pass your
  Phase 2 decoder with `--retrained-decoder` (see Phase 2).
- The model learned gene **knockdown** (turning a gene down), not knockout
  (deleting it), and expects each gene described by its knowledge-graph
  sentence, not its symbol. `cglab.hub.kg_sentence` handles this and raises a
  clear error for genes with no sentence.

---

## Things that are not in the plan, deliberately

- **Predicting whether treatment will work.** The model has no training signal
  linking gene shifts to clinical outcome. Not attempted.
- **Calling divergence "relapse risk".** Predicted divergence is a
  transcriptional observation. Naming it escape or relapse is an inferential
  leap with nothing behind it. Describe the divergence; stop there.
- **One grand combined score.** Collapsing five themes into a single
  win/lose number hides exactly the information you are looking for. The
  output is a vector.
