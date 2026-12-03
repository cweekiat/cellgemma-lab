# Reading the output

Every run writes a folder under `results/`:

| File | What's in it |
|---|---|
| `manifest.json` | exactly what was run: model, decoders, repeats, machine, whether it was a mock |
| `conditions.json` | full detail including the model's raw text answers |
| `theme_scores.csv` | one row per condition × theme — the main table |
| `focus_genes.csv` | individual genes worth naming (PD-L1, JAK2, B2M …) |
| `divergences.json` | Phase 3+ only: where the two populations differ |

## A theme score line, decoded

```
     interferon_response: +0.0200 (sd 0.0064) z=+2.59 p=0.014 [24 genes] -> up
```

| Part | Meaning |
|---|---|
| `interferon_response` | which of the five themes |
| `+0.0200` | average predicted change across that theme's genes. Positive = more active |
| `sd 0.0064` | spread **across repeated runs of the model**. Large = the model is unsure |
| `z=+2.59` | how far from chance, in standard deviations |
| `p=0.014` | how often random, activity-matched gene sets did this well. Lower = less likely coincidence |
| `[24 genes]` | how many of the theme's genes were present in your data |
| `-> up` | the call. Reads "no clear change" when p > 0.05 |

### Why the chance comparison exists

Pick any 20 genes, average their predicted change, and you get a number. The
number always looks like something. The real question is whether 20 **random**
genes of similar activity level would have given you the same number.

So every theme is compared against 2,000 random gene sets, matched on activity
level (busy genes behave differently from quiet ones, so a fair comparison has
to match on that). **A theme score without its null is not a result.**

## Check this first, before reading any score

```
run-to-run agreement (Jaccard, up genes): 0.010
```

CellGemma's answers are random — Google's recommended settings sample from a
distribution. Ask twice, get two different answers.

This number says how much repeated runs agree. **0 = no agreement at all,
1 = identical.** If it is near zero, the model is effectively guessing for your
input and nothing below it means anything. Report it in any write-up.

Phase 0 requires > 0.15 before proceeding.

## The two kinds of "change" — getting this wrong is silent and fatal

Each prediction carries two numbers, and the file records which was used
(`metric` column):

**`residual`** (the default) — only the part specific to the perturbation you
asked about.

**`total_lfc`** — the change from untreated cells, which *includes* a
dataset-wide average shift.

That average shift is **the same fixed number for every condition you run with
a given decoder.** So if you compare two conditions using `total_lfc`, part of
what you are comparing is a constant to itself, and everything looks falsely
similar.

This is not hypothetical. In this project's own dry run — with a deliberately
random model that should show no agreement whatsoever — the two populations
appeared to agree at Spearman **+0.96** using `total_lfc`. Switching to
`residual` dropped it to **+0.16**, which is what a random model should give.
Significant-looking themes went from 2 out of 10 to 0 out of 10.

Use `residual` for any comparison. Use `total_lfc` only to describe one
condition on its own.

## The five themes

| Theme | The question it answers |
|---|---|
| `death_stress` | Is the cell being pushed towards dying or stalling? Up = the drug is doing something |
| `proliferation` | Is the cell still being told to divide? **Down is the good direction** |
| `antigen_presentation` | Can the immune system still see this cell? Down = going invisible |
| `interferon_response` | Is the alarm-signal wiring intact? This is what PD-1 drugs depend on |
| `nfkb_survival` | Hodgkin lymphoma's main survival switch. Still up = the cell has an escape route |

### On PD-L1 specifically

`CD274` (the PD-L1 gene) sits inside `interferon_response`, on purpose.

It is tempting to treat PD-L1 going up as bad — it is the cancer's shield. But
in a tumour already scoring 100% on PD-L1 and being treated with a PD-1
blocker, **high PD-L1 is the marker that predicts benefit.** PD-L1 rising in
response to interferon is evidence the circuit works. A design that scored
"PD-L1 down" as the win would be pointing the wrong way.

Also, PD-L1 and immune visibility are both switched on by the same interferon
signal, so they usually move **together**. Asking for one up and the other down
is asking for a decoupling that is rare and may not exist.

## The divergence output

```
drug:etoposide@0.5uM: PMBCL-like vs NScHL-like
  overall agreement (Spearman): +0.157
           proliferation: difference +0.0049
    antigen_presentation: difference -0.0039
```

- **Spearman** near +1 = the two populations react alike. Near 0 = they react
  differently. This is the headline number for the project's question.
- **Per-theme differences** localise *where* they differ.
- **`weaker_population`** names the side with the weaker death/stress response
  — the half a given drug covers less well. Only filled in when at least one
  side was significant.

Report this as **divergence**, not as relapse risk. The model has no training
signal linking a gene shift to which cells survive and come back.

## Sanity checks before believing anything

1. `is_mock` is `false` in the manifest.
2. Run-to-run agreement is above 0.15.
3. Negative controls moved fewer themes than positive controls.
4. `metric` is `residual` for every comparison.
5. Both sides of a comparison used the same decoder.
6. Gene coverage is decent — a theme scored on 4 of 20 genes is not a theme.
7. The result survives a change of baseline cell (`--cell-idx`).

## And then

A prediction is a ranked guess. The output of this project is a **shortlist for
the laboratory**: which drug, which dose, which gene pair to test first. Nothing
here is evidence about a patient, and nothing here should be presented as such.
