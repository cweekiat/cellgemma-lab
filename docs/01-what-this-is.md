# What this project is, in plain English

No biology background assumed. If you already know the field, skip to
[03-research-plan.md](03-research-plan.md).

## The patient situation

Lymphoma is a cancer of white blood cells. There are many types. This project
concerns an unusual case where **two different types are present in the same
tumour at the same time**:

- **PMBCL** — primary mediastinal B-cell lymphoma. "Mediastinal" means it grows
  in the chest, between the lungs. It comes from B-cells, the white blood cells
  that make antibodies.
- **NScHL** — nodular sclerosis classic Hodgkin lymphoma. A different lymphoma,
  also usually in the chest. Its cancer cells are called HRS cells. They are
  large, strange-looking, and — importantly for us — **rare**. In a Hodgkin
  tumour, typically fewer than 1 in 50 cells is actually cancerous; the rest are
  ordinary immune cells that the tumour has recruited.

When both appear together it's called a **composite lymphoma**. It is rare.
These two diseases are biological cousins — they sit at opposite ends of a
spectrum, and cases in the middle are called "grey zone" lymphoma.

### Why they are cousins: one stretch of DNA

Both diseases very often have extra copies of a small region of chromosome 9,
labelled **9p24.1**. That region contains three genes that matter here:

| Gene | What it does |
|---|---|
| `JAK2` | relays an alarm signal from the immune system into the cell |
| `CD274` | makes the **PD-L1** protein |
| `PDCD1LG2` | makes PD-L2, a close relative |

**PD-L1 is a "don't attack me" badge.** Healthy cells use it so the immune
system doesn't destroy them. Cancer cells that display a lot of PD-L1 are
effectively holding up a shield: T-cells (the immune system's killers) arrive,
read the badge, and stand down.

### What "PD-L1 TPS 100%" means

TPS = Tumour Proportion Score. A pathologist stains a slice of the tumour for
PD-L1 protein and counts what fraction of cancer cells show it. **100% means
every cancer cell examined was displaying the shield.** That is as high as the
measurement goes.

That sounds bad, and it is — but it also points at a treatment.

### The two treatments in the question

- **DA-EPOCH-R** — a chemotherapy combination. Six agents, five of which are
  small molecules that poison dividing cells in different ways, plus one
  antibody (rituximab). "DA" means dose-adjusted: doses are tuned per patient.
- **Nivolumab** — a completely different idea. It is an antibody that blocks
  PD-1, the receptor on T-cells that *reads* the PD-L1 badge. Block the reader
  and the T-cell stops standing down. It doesn't attack the cancer; it removes
  the cancer's shield.

Because both PMBCL and Hodgkin lymphoma over-display PD-L1, drugs like
nivolumab work unusually well in them. Hence the interest in combining the two
approaches.

## The research question

In this tumour there are **two different kinds of cancer cell sitting side by
side**. A single treatment has to deal with both.

So: *do they react the same way to the same drug?*

- If **yes** — one treatment plausibly covers the whole tumour.
- If **no** — one half may be less well covered, and that half is where the
  disease could come back from. That is a hypothesis worth testing in a lab.

Nobody can read this off a slide. You need to look at what the cells are
actually doing, gene by gene.

## What CellGemma is

**CellGemma is a prediction model from Google that answers one shape of
question: "if I do X to this cell, which genes become more or less active?"**

It is built on Gemma, a large language model, but it does not chat. Google
extended its vocabulary so that each human gene is a single "word". You then
feed it a cell described as a ranked list of its busiest genes — effectively a
sentence whose words are gene names — plus a description of what you are doing
to the cell. It replies with another list:

```
+MYC +HSPA5 +CDKN1A -TOP2A -MKI67 ...
```

`+` means more active, `-` means less active, and the order matters: genes
listed first are predicted to change most. A second, tiny network (the
"decoder") converts that ranking into actual numbers.

### What it can and cannot do — this is the important part

**It can:** predict which genes shift when you apply a drug, switch off a gene,
or apply an immune signal. It was trained on millions of such experiments.

**It cannot:**

- diagnose anything
- predict whether a patient will respond to treatment
- predict survival, side effects, or the right dose
- simulate antibodies (rituximab, nivolumab) — they are large proteins, have no
  small-molecule structure, and were not in its training data
- replace an experiment

Google states this plainly: the model is *"intended strictly for research
purposes and must not be used for clinical diagnosis, patient care, or medical
decision-making."* Its predictions are correlated with reality at roughly
0.15–0.6 depending on the task — genuinely useful for ranking ideas, nowhere
near good enough to decide anything.

**So this project generates hypotheses to test in a laboratory. It does not
inform the care of any patient.** Treatment decisions belong to the treating
team and to clinical trial evidence.

## How we get at nivolumab indirectly

Since nivolumab cannot be simulated, we go after the biology it depends on.

Nivolumab works by letting T-cells attack again. When T-cells attack, they
release a signal called **interferon-gamma** (gene name `IFNG`). That signal
travels into the cancer cell through `JAK2` and switches on two things: the
machinery that makes the cell visible to the immune system, *and* PD-L1 itself
(the cell's defensive response).

So the useful question becomes: **is that wiring intact in both halves of the
tumour?** If one half cannot receive the interferon signal properly, releasing
the T-cells may do less there. That we *can* simulate — `IFNG` is in the
model's repertoire.

Note the consequence: in this project **PD-L1 going up is a sign the wiring
works**, not a bad result. That is why `CD274` sits in the "interferon response"
theme rather than in some list of villains.

## What the code here actually does

1. Takes gene-activity data for each cell population and formats it exactly the
   way CellGemma expects (the layout is fixed; changing it degrades results).
2. Asks the model the same question **many times**, because its answers are
   random — one answer is one coin flip.
3. Converts the answers to numbers using the right decoder.
4. Summarises each answer along five biological themes, and checks each theme
   against **random gene sets of similar activity level**, so you can tell a
   real signal from an arithmetic coincidence.
5. Compares the two cell populations and ranks the conditions where they differ
   most — the output that answers the research question.

Next: [02-where-to-run.md](02-where-to-run.md) for whether your machine can do
this, and [03-research-plan.md](03-research-plan.md) for the experiment order.
