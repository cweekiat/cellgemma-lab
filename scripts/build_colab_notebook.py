#!/usr/bin/env python3
"""Generate the self-contained Colab notebook from the tested library.

Why a generator: the notebook must be runnable on a bare Colab VM with no git
remote, so it carries the library inside it. Rather than hand-copying code into
notebook cells (which drifts from the tested source), this script bundles
src/cglab and data/smiles.json at build time and embeds them. One source of
truth; regenerate after any library change.

Run:  python scripts/build_colab_notebook.py
Out:  notebooks/CellGemma_Composite_Lymphoma.ipynb
"""

from __future__ import annotations

import base64
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "CellGemma_Composite_Lymphoma.ipynb"


# ==========================================================================
# Bundle the library
# ==========================================================================


def build_bundle() -> str:
    """tar.gz -> base64 of the library, laid out so panel.py's paths resolve."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for src in sorted((ROOT / "src" / "cglab").glob("*.py")):
            tar.add(src, arcname=f"project/src/cglab/{src.name}")
        tar.add(ROOT / "data" / "smiles.json", arcname="project/data/smiles.json")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def chunked(text: str, width: int = 76) -> list[str]:
    return [text[i : i + width] for i in range(0, len(text), width)]


# ==========================================================================
# Cell helpers
# ==========================================================================


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str, collapsed: bool = False) -> dict:
    meta: dict = {}
    if collapsed:
        meta["cellView"] = "form"
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": meta,
        "outputs": [],
        "source": _lines(text),
    }


def _lines(text: str) -> list[str]:
    text = text.strip("\n")
    lines = text.split("\n")
    return [ln + "\n" for ln in lines[:-1]] + [lines[-1]]


# ==========================================================================
# Notebook content
# ==========================================================================

HYPOTHESIS_MD = r"""
# Composite PMBCL + NScHL lymphoma: do both halves of the tumour respond alike?

### A CellGemma study — research use only

> **This notebook cannot and does not make claims about any patient.** Google states
> CellGemma is *"intended strictly for research purposes and must not be used for clinical
> diagnosis, patient care, or medical decision-making."* Everything below produces
> **hypotheses to test in a laboratory**. Treatment decisions belong to a treating team and
> to clinical trial evidence.

---

## 1. The situation, for a reader with no medical background

Lymphoma is a cancer of white blood cells. This study concerns a rare case in which **two
different lymphomas occupy the same tumour at the same time** — a *composite* lymphoma:

| | **PMBCL** | **NScHL** |
|---|---|---|
| Full name | Primary mediastinal B-cell lymphoma | Nodular sclerosis classic Hodgkin lymphoma |
| Where | Chest, between the lungs | Chest, between the lungs |
| Cancer cell | B-cell derived, forms sheets of tumour | Large "HRS" cells |
| How many cancer cells | Most cells in the tumour | **Usually under 1–2%** — the rest are recruited immune cells |
| Growth | Fast-dividing | HRS cells divide comparatively little |
| Main survival wiring | JAK–STAT signalling | **NF-κB signalling** |

They are biological cousins. Cases that sit between them are called **grey zone lymphoma**,
and a composite case is the extreme end of that spectrum — both ends present at once.

### The shared genetic feature: 9p24.1

Both diseases very often carry **extra copies of a small stretch of chromosome 9** called
9p24.1. Three genes on it matter here:

| Gene | Protein | What it does |
|---|---|---|
| `JAK2` | JAK2 kinase | relays the immune system's alarm signal into the cell |
| `CD274` | **PD-L1** | a "don't attack me" badge displayed on the cell surface |
| `PDCD1LG2` | PD-L2 | a close relative of PD-L1 |

**PD-L1 is a brake pedal for the immune system.** Healthy cells display it so that T-cells
(the immune system's killers) do not destroy them. A cancer cell that displays a lot of
PD-L1 is holding up a forged permit: T-cells arrive, read it, and stand down.

**"PD-L1 TPS 100%"** means a pathologist stained the tumour and *every cancer cell examined*
was displaying the badge. That is the top of the scale.

### The two treatment ideas

- **DA-EPOCH-R** — chemotherapy. Five small-molecule drugs that poison dividing cells in
  different ways, plus one antibody (rituximab). "DA" = dose-adjusted per patient.
- **Nivolumab** — a different idea entirely. An antibody that blocks **PD-1**, the receptor
  on T-cells that *reads* the PD-L1 badge. It does not attack the cancer; it stops the
  cancer's permit from working.

Because both PMBCL and Hodgkin lymphoma over-display PD-L1, PD-1 blockers work unusually
well in them. That is why combining the two approaches is of interest.

---

## 2. The research hypothesis

### The question

A single treatment has to deal with **two different kinds of cancer cell sitting side by
side**. Do they react the same way to the same drug?

### H₀ — the null hypothesis (single-programme model)

> The PMBCL-like and HRS-like components share a common transcriptional response programme.
> A regimen's effect on one component predicts its effect on the other, so a single regimen
> covers the whole tumour evenly.

**What H₀ predicts in our data:** high rank correlation between the two components' predicted
responses across all conditions, and no theme difference exceeding the null band.

### H₁ — the divergence hypothesis

> The two components diverge **systematically, not randomly**, and the divergence is
> structured along two independent axes.

#### Axis A — cytotoxic coverage

Every small molecule in EPOCH works, directly or indirectly, on **dividing** cells:
etoposide and doxorubicin damage DNA during replication, vincristine wrecks the machinery of
cell division, cyclophosphamide's active metabolite cross-links DNA. HRS cells divide less
and lean on NF-κB for survival rather than on proliferative drive.

**Prediction A1.** For the antiproliferative agents, the `death_stress` response is weaker in
the HRS-like component than in the PMBCL-like component.
**Prediction A2.** `nfkb_survival` remains elevated in the HRS-like component after those
agents — i.e. an escape route is left open.
**If A1 and A2 hold:** the chemotherapy backbone covers one half of this tumour less well
than the other, and that half is the biologically plausible source of residual disease.

#### Axis B — why the PD-L1 badge is up, and whether the wiring still works

PD-L1 can be high for two quite different reasons:

1. **Genomic / constitutive** — 9p24.1 amplification drives it regardless of surroundings.
2. **Inflammatory / induced** — T-cells release **interferon-gamma** (`IFNG`), which travels
   in via `JAK2` → `STAT1` and switches PD-L1 on as a defensive response.

This distinction matters because **nivolumab's whole mechanism runs through that same
interferon circuit.** Blocking PD-1 releases T-cells; released T-cells make interferon-gamma;
interferon-gamma acts on the tumour cell. If a component cannot receive that signal properly,
releasing the T-cells does less there.

And classic Hodgkin lymphoma frequently damages exactly the genes needed to *be seen* —
`B2M` and `CIITA` losses are common, which blinds the immune system to the cell even when
the brake is released.

**Prediction B1.** `IFNG` stimulation induces the `interferon_response` theme — including
`CD274` — more strongly in the component whose `JAK2`→`STAT1` wiring is intact.
**Prediction B2.** The `antigen_presentation` theme is less inducible in the HRS-like
component, consistent with `B2M`/`CIITA` disruption.
**Prediction B3.** Knocking down `JAK2` collapses the interferon/PD-L1 module more in the
*interferon-driven* component than in the *constitutively* PD-L1-high one. `SOCS1` (the brake
on this circuit, frequently broken in PMBCL) should do the opposite — amplify it.

> ### Important sign convention
> **PD-L1 going UP is a good sign in this study, not a bad one.**
> In a tumour already at TPS 100% being given a PD-1 blocker, high PD-L1 is the marker that
> *predicts benefit*. PD-L1 rising in response to interferon is evidence the circuit works.
> A design that scored "PD-L1 down" as the win would be pointing the wrong way — and because
> PD-L1 and immune visibility are switched on by the *same* signal, they usually move
> **together**. Asking for one up and the other down demands a decoupling that is rare and
> may not exist.

### Why this is worth asking beyond one case

- **9p24.1 is a shared dependency** across a whole spectrum of mediastinal lymphomas. Whatever
  is learned about how its circuit responds generalises along that spectrum.
- **Grey zone lymphoma has no settled treatment standard**, precisely because it is neither
  disease cleanly. A principled way to ask "which component does this regimen cover?" is
  useful well beyond composite cases.
- **The method is reusable.** Any tumour with two coexisting malignant populations —
  transformed follicular lymphoma, Richter transformation, mixed-histology solid tumours —
  poses the identical question.

### What would refute H₁

Pre-committing to this matters; a hypothesis that cannot fail is not a hypothesis.

| Observation | Verdict |
|---|---|
| Rank correlation > 0.8 across all conditions, no theme difference beyond the null band | **H₁ refuted.** Single-programme model fits; one regimen covers both. |
| Differences present but no better than random gene sets of matched activity | **No result.** Reading noise. |
| Repeated model runs disagree (Jaccard ≤ 0.15) | **Inconclusive.** The model is guessing for this input. |
| Negative controls as "active" as positive controls | **Pipeline invalid.** Stop and fix. |
| Differences exceed the null, reproduce across baseline cells, and follow the A1/A2/B1/B2 pattern | **H₁ supported** — as a hypothesis for the bench, nothing more. |

### What this study deliberately does *not* claim

- **No efficacy prediction.** CellGemma has no training signal linking gene shifts to clinical
  outcome. Published accuracy is correlation ≈ 0.15–0.6 — useful for *ranking ideas*, nowhere
  near deciding anything.
- **No relapse-risk claim.** Predicted divergence is a transcriptional observation. Calling it
  "escape" or "relapse risk" is an inferential leap with nothing behind it.
- **No antibody simulation.** Rituximab and nivolumab are large proteins with no small-molecule
  structure and were absent from CellGemma's training data. They are excluded explicitly;
  nivolumab's biology is reached indirectly via interferon-gamma, as described above.
"""

VIZ_CODE = r'''
#@title Plotting and interactive helpers (run me) { display-mode: "form" }
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

mpl.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 160,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Palette: one colour per population, one per direction.
C_PMBCL = "#2b6cb0"   # blue
C_HRS   = "#b7791f"   # amber
C_UP    = "#c53030"   # red
C_DOWN  = "#2f855a"   # green
C_NULL  = "#cbd5e0"   # grey band
C_TEXT  = "#1a202c"

THEME_LABELS = {
    "death_stress": "Death /\nstress",
    "proliferation": "Growth /\ndivision",
    "antigen_presentation": "Immune\nvisibility",
    "interferon_response": "Interferon\ncircuit",
    "nfkb_survival": "NF-kB\nsurvival",
}
THEME_ORDER = ["death_stress", "proliferation", "antigen_presentation",
               "interferon_response", "nfkb_survival"]


def _order(themes):
    return [t for t in THEME_ORDER if t in themes]


# ----------------------------------------------------------------------
# 1. The hypothesis, drawn
# ----------------------------------------------------------------------

THEME_FLAT = {
    "death_stress": "Death / stress",
    "proliferation": "Growth / division",
    "antigen_presentation": "Immune visibility",
    "interferon_response": "Interferon circuit",
    "nfkb_survival": "NF-kB survival",
}


def plot_hypothesis_schematic():
    fig = plt.figure(figsize=(14.2, 8.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.42, wspace=0.30,
                          left=.05, right=.97, top=.90, bottom=.07)

    # --- A: one tumour, two cancer cell types -------------------------
    ax = fig.add_subplot(gs[0, 0])
    ax.set_title("A. One tumour, two cancers", loc="left", pad=8)
    rng = np.random.default_rng(3)
    bg = rng.uniform(0.05, 0.95, size=(220, 2))
    ax.scatter(bg[:, 0], bg[:, 1], s=9, c="#e2e8f0", edgecolors="none", zorder=1)
    pm = rng.normal([0.32, 0.50], [0.10, 0.14], size=(90, 2))
    ax.scatter(pm[:, 0], pm[:, 1], s=24, c=C_PMBCL, alpha=.85, edgecolors="none", zorder=2)
    hrs = rng.normal([0.74, 0.45], [0.08, 0.12], size=(9, 2))
    ax.scatter(hrs[:, 0], hrs[:, 1], s=180, c=C_HRS, alpha=.9,
               edgecolors="white", linewidths=1.4, zorder=3)
    ax.text(0.30, 0.95, "PMBCL cells\nmany, fast-dividing", ha="center", va="top",
            fontsize=8, color=C_PMBCL, weight="bold")
    ax.text(0.75, 0.95, "HRS cells\nfew, slow", ha="center", va="top",
            fontsize=8, color=C_HRS, weight="bold")
    ax.text(0.5, 0.04, "grey = recruited immune cells", ha="center",
            fontsize=7.4, color="#718096", style="italic")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True); sp.set_color("#cbd5e0")

    # --- B: the shared 9p24.1 region ---------------------------------
    ax = fig.add_subplot(gs[0, 1])
    ax.set_title("B. Shared genetic feature: 9p24.1", loc="left", pad=8)
    ax.add_patch(FancyBboxPatch((0.03, 0.70), 0.94, 0.17, boxstyle="round,pad=0.010",
                                fc="#edf2f7", ec="#a0aec0", lw=.9))
    for i, (g, lbl) in enumerate([("JAK2", "signal relay"),
                                  ("CD274", "makes PD-L1"),
                                  ("PDCD1LG2", "makes PD-L2")]):
        x = 0.185 + i * 0.315
        ax.add_patch(FancyBboxPatch((x - 0.142, 0.745), 0.284, 0.080,
                                    boxstyle="round,pad=0.006", fc=C_UP, ec="none", alpha=.88))
        ax.text(x, 0.785, g, ha="center", va="center", color="white",
                fontsize=8.0, weight="bold")
        ax.text(x, 0.695, lbl, ha="center", va="top", fontsize=7.0, color="#4a5568")
    ax.add_patch(FancyArrowPatch((0.5, 0.645), (0.5, 0.575), arrowstyle="-|>",
                                 mutation_scale=12, color=C_TEXT, lw=1.5))
    ax.text(0.5, 0.545, "extra copies  \u2192  lots of PD-L1 on the surface",
            ha="center", va="top", fontsize=8.6, weight="bold")
    ax.text(0.5, 0.435, "PD-L1 is a \u201cdon\u2019t attack me\u201d badge.\n"
                        "TPS 100% = every cancer cell\nexamined was showing it.",
            ha="center", va="top", fontsize=8.0, color="#4a5568", linespacing=1.45)
    ax.text(0.5, 0.135, "Present in BOTH diseases\n\u2192 why PD-1 blockers work in both",
            ha="center", va="top", fontsize=8.2, color=C_PMBCL, weight="bold",
            linespacing=1.4)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # --- C: the interferon circuit nivolumab depends on ---------------
    ax = fig.add_subplot(gs[0, 2])
    ax.set_title("C. How nivolumab acts \u2014 indirectly", loc="left", pad=8)
    nodes = [
        (0.21, 0.86, "nivolumab\nblocks PD-1", "#805ad5"),
        (0.21, 0.58, "T-cell freed", "#3182ce"),
        (0.21, 0.30, "releases\ninterferon-\u03b3", "#319795"),
        (0.73, 0.30, "JAK2 relays\nit inward", C_HRS),
        (0.73, 0.58, "visibility UP", C_DOWN),
        (0.73, 0.86, "PD-L1 UP", C_UP),
    ]
    for x, y, lbl, col in nodes:
        ax.add_patch(FancyBboxPatch((x - 0.185, y - 0.082), 0.37, 0.164,
                                    boxstyle="round,pad=0.008", fc=col, ec="none", alpha=.88))
        ax.text(x, y, lbl, ha="center", va="center", color="white",
                fontsize=7.6, weight="bold", linespacing=1.3)
    for a, b in [((0.21, 0.772), (0.21, 0.667)), ((0.21, 0.492), (0.21, 0.387)),
                 ((0.40, 0.30), (0.540, 0.30)), ((0.73, 0.387), (0.73, 0.492)),
                 ((0.73, 0.667), (0.73, 0.772))]:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11,
                                     color=C_TEXT, lw=1.4))
    ax.text(0.5, 0.03,
            "The drug is an antibody \u2014 CellGemma cannot simulate it.\n"
            "But it CAN simulate interferon-\u03b3, which is how the\n"
            "drug\u2019s effect actually reaches the tumour cell.",
            ha="center", va="bottom", fontsize=7.4, color="#4a5568",
            style="italic", linespacing=1.45)
    ax.set_xlim(0, 1); ax.set_ylim(-0.02, 1); ax.axis("off")

    # --- D / E: H0 vs H1 ----------------------------------------------
    th = np.arange(5); w = 0.36
    labels = [THEME_FLAT[t] for t in THEME_ORDER]

    ax = fig.add_subplot(gs[1, 0])
    h0_a = np.array([.55, -.50, .22, .40, -.30])
    h0_b = h0_a + np.random.default_rng(1).normal(0, .03, 5)
    ax.barh(th + w/2, h0_a, height=w, color=C_PMBCL, label="PMBCL-like")
    ax.barh(th - w/2, h0_b, height=w, color=C_HRS, label="HRS-like")
    ax.set_yticks(th); ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="#4a5568", lw=.9)
    ax.set_xlim(-.75, .75)
    ax.set_xlabel("predicted change", fontsize=8.5)
    ax.set_title("D. H\u2080 \u2014 bars match:\n     one regimen covers both",
                 loc="left", color="#2f855a", fontsize=10, pad=6)
    ax.legend(fontsize=7.2, loc="lower left", frameon=False,
              bbox_to_anchor=(0.0, -0.02))

    ax = fig.add_subplot(gs[1, 1])
    h1_a = np.array([.62, -.55, .25, .48, -.35])
    h1_b = np.array([.18, -.14, .05, .12, .22])
    ax.barh(th + w/2, h1_a, height=w, color=C_PMBCL)
    ax.barh(th - w/2, h1_b, height=w, color=C_HRS)
    ax.set_yticks(th); ax.set_yticklabels([])
    ax.axvline(0, color="#4a5568", lw=.9)
    ax.set_xlim(-.75, .75)
    ax.set_xlabel("predicted change", fontsize=8.5)
    ax.set_title("E. H\u2081 \u2014 bars diverge:\n     one half covered less well",
                 loc="left", color="#c53030", fontsize=10, pad=6)
    ax.annotate("weaker death response,\nNF-kB still ON",
                xy=(.22, 4.0), xytext=(-.68, 2.1),
                fontsize=7.2, color=C_HRS, weight="bold", linespacing=1.4,
                arrowprops=dict(arrowstyle="-|>", color=C_HRS, lw=1.1,
                                connectionstyle="arc3,rad=-0.25"))

    # --- F: what each answer is for -----------------------------------
    ax = fig.add_subplot(gs[1, 2])
    ax.set_title("F. What each answer is good for", loc="left", pad=8)
    rows = [
        ("H\u2080 supported", "single-programme model fits;\nno divergence to chase", "#2f855a"),
        ("H\u2081 Axis A", "names the half with weaker\ncytotoxic coverage \u2192 test ex vivo", "#b7791f"),
        ("H\u2081 Axis B", "names the half that can receive\nthe interferon signal \u2192 flow assay", "#805ad5"),
        ("Neither", "runs disagree, or the null was\nnot beaten \u2192 no result", "#718096"),
    ]
    for i, (head, body, col) in enumerate(rows):
        y = 0.88 - i * 0.245
        ax.add_patch(FancyBboxPatch((0.01, y - 0.145), 0.98, 0.205,
                                    boxstyle="round,pad=0.008", fc=col, ec="none", alpha=.13))
        ax.text(0.05, y + 0.015, head, fontsize=8.6, weight="bold", color=col, va="center")
        ax.text(0.05, y - 0.085, body, fontsize=7.4, color="#2d3748", va="center",
                linespacing=1.45)
    ax.set_xlim(0, 1); ax.set_ylim(-0.08, 1); ax.axis("off")

    fig.suptitle("The research hypothesis at a glance", fontsize=14, weight="bold", y=0.975)
    plt.show()


# ----------------------------------------------------------------------
# 1b. Phase 1 baselines
# ----------------------------------------------------------------------

def plot_baseline_comparison(baselines, focus, top_n=2500):
    """Are the two starting profiles different, and is 9p24.1 switched on?

    Left: how similar the two profiles are overall. They SHOULD be broadly
    similar - both are B-cell-lineage lymphomas - so a correlation near 1 is
    reassuring, not suspicious. What matters is the scatter off the diagonal.
    Right: the genes the whole study rests on, which must not be at zero.
    """
    labels = list(baselines)
    if len(labels) != 2:
        raise ValueError(f"need exactly two baselines, got {len(labels)}")
    a, b = baselines[labels[0]], baselines[labels[1]]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1),
                             gridspec_kw=dict(width_ratios=[1.15, 1]))

    # --- overall similarity -------------------------------------------
    ax = axes[0]
    on = (a.ctrl_expr > 0) | (b.ctrl_expr > 0)
    xs, ys = a.ctrl_expr[on], b.ctrl_expr[on]
    if len(xs) > top_n:
        idx = np.random.default_rng(0).choice(len(xs), top_n, replace=False)
        xs, ys = xs[idx], ys[idx]
    ax.scatter(xs, ys, s=5, alpha=.25, color=C_PMBCL, edgecolors="none")
    lim = float(max(xs.max(), ys.max())) * 1.05 if len(xs) else 1.0
    ax.plot([0, lim], [0, lim], color="#4a5568", lw=.9, ls="--")
    r = float(np.corrcoef(a.ctrl_expr[on], b.ctrl_expr[on])[0, 1]) if on.sum() > 2 else float("nan")
    ax.set_xlabel(f"{labels[0]}  (log activity)", fontsize=9)
    ax.set_ylabel(f"{labels[1]}  (log activity)", fontsize=9)
    ax.set_title(f"Starting profiles compared   r = {r:+.3f}", loc="left")
    ax.text(.985, .04, f"{int(on.sum()):,} genes expressed in at least one",
            transform=ax.transAxes, ha="right", fontsize=7.4, color="#718096")

    # --- the 9p24.1 block ----------------------------------------------
    ax = axes[1]
    focus = [g for g in focus if g in a.gene_to_idx and g in b.gene_to_idx]
    x = np.arange(len(focus))
    va = [a.ctrl_expr[a.gene_to_idx[g]] for g in focus]
    vb = [b.ctrl_expr[b.gene_to_idx[g]] for g in focus]
    ax.bar(x - .19, va, .38, color=C_PMBCL, label=labels[0])
    ax.bar(x + .19, vb, .38, color=C_HRS, label=labels[1])
    ax.axhline(0.1, color=C_UP, lw=1, ls=":")
    ax.text(-.45, 0.14, "detection floor", fontsize=7, color=C_UP,
            ha="left", va="bottom")
    ax.set_xticks(x); ax.set_xticklabels(focus, fontsize=8.5)
    ax.set_ylabel("log activity", fontsize=9)
    ax.set_title("9p24.1 - the lesion both diseases share", loc="left")
    ax.legend(fontsize=8, frameon=False)

    fig.text(.5, .005, "Any bar on the floor means the data is wrong, not the hypothesis.",
             ha="center", fontsize=7.4, color="#718096")
    fig.tight_layout(rect=(0, .035, 1, 1))
    plt.show()


# ----------------------------------------------------------------------
# 2. Scoring a single condition
# ----------------------------------------------------------------------

def plot_theme_bars(result, ax=None, title=None, color=C_PMBCL):
    """Theme scores with the band that random gene sets produced."""
    names = _order(result.themes)
    if ax is None:
        _, ax = plt.subplots(figsize=(7.2, 3.4))
    x = np.arange(len(names))
    scores = [result.themes[n].score for n in names]
    sds = [result.themes[n].sd for n in names]
    for i, n in enumerate(names):
        t = result.themes[n]
        ax.add_patch(plt.Rectangle((i - .42, t.null_mean - 2 * t.null_sd), .84,
                                   4 * t.null_sd, color=C_NULL, alpha=.75, zorder=1))
    bars = ax.bar(x, scores, yerr=sds, capsize=3, width=.6, color=color,
                  zorder=3, error_kw=dict(lw=1, ecolor="#2d3748"))
    for i, n in enumerate(names):
        t = result.themes[n]
        if t.p_empirical <= 0.05:
            off = (1 if scores[i] >= 0 else -1) * (abs(sds[i]) + abs(scores[i]) * .08 + 1e-4)
            ax.text(i, scores[i] + off, "*", ha="center",
                    va="bottom" if scores[i] >= 0 else "top",
                    fontsize=15, weight="bold", color=C_UP)
        bars[i].set_alpha(1.0 if t.p_empirical <= 0.05 else 0.45)
    ax.axhline(0, color="#4a5568", lw=.9)
    ax.set_xticks(x)
    ax.set_xticklabels([THEME_LABELS[n] for n in names], fontsize=8)
    ax.set_ylabel("predicted change", fontsize=9)
    ax.set_title(title or result.label, loc="left")
    ax.text(.995, .02, "grey = what random gene sets did   *  = beats chance (p<=0.05)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2, color="#718096")
    return ax


def plot_reproducibility(results):
    """The gate: do repeated runs of the model agree at all?"""
    fig, ax = plt.subplots(figsize=(7.4, max(2.2, .38 * len(results))))
    labels = [r.label for r in results]
    vals = [r.repro["jaccard_up"] for r in results]
    y = np.arange(len(labels))
    cols = [C_DOWN if v > .15 else C_UP for v in vals]
    ax.barh(y, vals, color=cols, height=.62)
    ax.axvline(.15, color=C_TEXT, ls="--", lw=1.2)
    ax.text(.152, len(labels) - .4, " minimum 0.15", fontsize=8, va="top")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("agreement between repeated runs (Jaccard, top genes)", fontsize=9)
    ax.set_xlim(0, max(.35, max(vals) * 1.2) if vals else 1)
    ax.set_title("Is the model answering consistently? (check this FIRST)", loc="left")
    plt.tight_layout(); plt.show()


def plot_gene_volcano(result, focus, top_label=12):
    """Per-gene: how big a change, and how often the model called it."""
    import numpy as np
    preds = result.predictions
    genes = preds[0].genes
    mat = np.vstack([p.predicted_residual for p in preds])
    mean = mat.mean(axis=0)
    called = np.zeros(len(genes))
    idx = {g.upper(): i for i, g in enumerate(genes)}
    for p in preds:
        for g in set(p.up) | set(p.down):
            called[idx[g.upper()]] += 1
    called /= len(preds)
    keep = called > 0
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.scatter(mean[keep], called[keep], s=12,
               c=[C_UP if v > 0 else C_DOWN for v in mean[keep]],
               alpha=.45, edgecolors="none")
    ranked = sorted(np.flatnonzero(keep), key=lambda i: -(abs(mean[i]) * called[i]))
    for i in ranked[:top_label]:
        ax.annotate(genes[i], (mean[i], called[i]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points", color="#2d3748")
    for g in focus:
        i = idx.get(g.upper())
        if i is not None and called[i] > 0:
            ax.scatter([mean[i]], [called[i]], s=90, facecolors="none",
                       edgecolors="#805ad5", linewidths=1.8, zorder=5)
            ax.annotate(g, (mean[i], called[i]), fontsize=8, weight="bold",
                        color="#805ad5", xytext=(4, -10), textcoords="offset points")
    ax.axvline(0, color="#4a5568", lw=.9)
    ax.set_xlabel("predicted change (perturbation-specific part)", fontsize=9)
    ax.set_ylabel("fraction of repeated runs\nthat called this gene", fontsize=9)
    ax.set_title(f"Gene-level view — {result.label}  ({result.population})", loc="left")
    ax.text(.995, .02, "circled = genes of special interest in this disease pair",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2, color="#805ad5")
    plt.tight_layout(); plt.show()


# ----------------------------------------------------------------------
# 3. Calibration (Phase 0)
# ----------------------------------------------------------------------

def plot_calibration(results, kinds):
    def n_sig(r):
        return sum(1 for t in r.themes.values() if t.p_empirical <= .05)
    pos = [r for r in results if kinds[r.label] == "positive"]
    neg = [r for r in results if kinds[r.label] == "negative"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 3.9),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    labels = [r.label.split(":", 1)[1] for r in pos + neg]
    vals = [n_sig(r) for r in pos + neg]
    cols = [C_PMBCL] * len(pos) + ["#a0aec0"] * len(neg)
    ax.bar(np.arange(len(vals)), vals, color=cols, width=.62)
    ax.set_xticks(np.arange(len(vals)))
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.8)
    ax.set_ylabel("themes that beat chance", fontsize=9)
    ax.set_title("Known-effect drugs vs inert molecules", loc="left")
    ax.text(.02, .95, "blue = should do something\ngrey = should do little",
            transform=ax.transAxes, fontsize=7.6, va="top", color="#4a5568")

    ax = axes[1]
    pm = np.mean([n_sig(r) for r in pos]) if pos else 0
    nm = np.mean([n_sig(r) for r in neg]) if neg else 0
    ax.bar([0, 1], [pm, nm], color=[C_PMBCL, "#a0aec0"], width=.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["positive\ncontrols", "negative\ncontrols"],
                                              fontsize=8.5)
    ax.set_ylabel("average themes moved", fontsize=9)
    verdict = "PASS — real drugs look more active" if nm < pm else "FAIL — reading noise"
    ax.set_title(verdict, loc="left",
                 color=C_DOWN if nm < pm else C_UP)
    plt.tight_layout(); plt.show()


# ----------------------------------------------------------------------
# 4. Two populations (Phase 3/4)
# ----------------------------------------------------------------------

def plot_theme_heatmap(res_a, res_b, name_a, name_b):
    """Condition x theme, one panel per population, as z-scores vs chance."""
    conds = [r.label for r in res_a]
    themes = _order(res_a[0].themes)
    def mat(res):
        return np.array([[r.themes[t].z for t in themes] for r in res])
    ma, mb = mat(res_a), mat(res_b)
    vmax = max(3.0, np.abs(np.concatenate([ma, mb])).max())
    fig, axes = plt.subplots(1, 2, figsize=(13.2, max(3.2, .34 * len(conds) + 1.6)),
                             sharey=True)
    for ax, m, nm in zip(axes, (ma, mb), (name_a, name_b)):
        im = ax.imshow(m, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(np.arange(len(themes)))
        ax.set_xticklabels([THEME_LABELS[t] for t in themes], fontsize=7.6)
        ax.set_title(nm, loc="left")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                if abs(m[i, j]) > vmax * .55:
                    ax.text(j, i, f"{m[i,j]:.1f}", ha="center", va="center",
                            fontsize=6.4, color="white")
    axes[0].set_yticks(np.arange(len(conds)))
    axes[0].set_yticklabels([c.replace("drug:", "").replace("cytokine:", "")
                             for c in conds], fontsize=7.4)
    fig.colorbar(im, ax=axes, shrink=.8, label="distance from chance (z)")
    fig.suptitle("Predicted response of each half of the tumour", fontsize=12,
                 weight="bold", x=.02, ha="left")
    plt.show()


def plot_divergence(divergences, top=12):
    """Ranked: where do the two halves differ most?"""
    ranked = sorted(divergences,
                    key=lambda d: -max((abs(v) for v in d.per_theme_difference.values()),
                                       default=0))[:top]
    fig, axes = plt.subplots(1, 2, figsize=(13.2, max(3.0, .36 * len(ranked) + 1.4)),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    y = np.arange(len(ranked))
    for i, d in enumerate(ranked):
        theme, diff = max(d.per_theme_difference.items(), key=lambda kv: abs(kv[1]))
        ax.barh(i, diff, color=C_PMBCL if diff > 0 else C_HRS, height=.62)
        ax.text(diff + (.0002 if diff > 0 else -.0002), i,
                f" {THEME_LABELS[theme].replace(chr(10), ' ')}",
                va="center", ha="left" if diff > 0 else "right", fontsize=7.2)
    ax.set_yticks(y)
    ax.set_yticklabels([d.condition.replace("drug:", "").replace("cytokine:", "")
                        for d in ranked], fontsize=7.4)
    ax.invert_yaxis(); ax.axvline(0, color="#4a5568", lw=.9)
    ax.set_xlabel("difference in theme score (PMBCL-like minus HRS-like)", fontsize=8.8)
    ax.set_title("Largest divergence per condition", loc="left")
    ax.margins(x=.22)

    ax = axes[1]
    rhos = [d.spearman_lfc for d in divergences]
    ax.hist(rhos, bins=12, color="#4a5568", alpha=.8)
    ax.axvline(0.8, color=C_DOWN, ls="--", lw=1.4)
    ax.text(.8, ax.get_ylim()[1] * .95, " H0 threshold\n (0.8)", fontsize=7.6,
            color=C_DOWN, va="top")
    ax.set_xlabel("agreement between the two halves (rank correlation)", fontsize=8.8)
    ax.set_ylabel("conditions", fontsize=9)
    med = float(np.median(rhos)) if rhos else float("nan")
    ax.set_title(f"median agreement = {med:+.2f}", loc="left",
                 color=C_DOWN if med > .8 else C_UP)
    plt.tight_layout(); plt.show()


def plot_population_scatter(res_a, res_b, name_a, name_b):
    """Theme by theme: if the halves agreed, points sit on the diagonal."""
    themes = _order(res_a[0].themes)
    fig, ax = plt.subplots(figsize=(5.6, 5.4))
    marks = ["o", "s", "^", "D", "v"]
    for k, t in enumerate(themes):
        xs = [r.themes[t].score for r in res_a]
        ys = [r.themes[t].score for r in res_b]
        ax.scatter(xs, ys, s=42, marker=marks[k % len(marks)], alpha=.78,
                   label=THEME_LABELS[t].replace("\n", " "), edgecolors="white", linewidths=.6)
    lim = max(abs(np.array(ax.get_xlim())).max(), abs(np.array(ax.get_ylim())).max())
    ax.plot([-lim, lim], [-lim, lim], color="#a0aec0", ls="--", lw=1.1, zorder=0)
    ax.axhline(0, color="#e2e8f0", lw=.9, zorder=0)
    ax.axvline(0, color="#e2e8f0", lw=.9, zorder=0)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel(f"{name_a}  (predicted change)", fontsize=9)
    ax.set_ylabel(f"{name_b}  (predicted change)", fontsize=9)
    ax.set_title("On the dashed line = both halves react alike", loc="left")
    ax.legend(fontsize=7.2, frameon=False, loc="upper left")
    plt.tight_layout(); plt.show()


def plot_focus_genes(res_a, res_b, name_a, name_b, condition_label, focus):
    """The genes that carry this disease pair's mechanism, side by side."""
    ra = next(r for r in res_a if r.label == condition_label)
    rb = next(r for r in res_b if r.label == condition_label)
    genes = [g for g in focus if g in ra.focus and g in rb.focus]
    if not genes:
        print("none of the focus genes were present in this gene list")
        return
    y = np.arange(len(genes)); w = .38
    fig, ax = plt.subplots(figsize=(8.6, max(2.6, .42 * len(genes) + 1.2)))
    ax.barh(y + w/2, [ra.focus[g]["mean_lfc"] for g in genes], height=w,
            xerr=[ra.focus[g]["sd"] for g in genes], color=C_PMBCL, label=name_a,
            error_kw=dict(lw=.8, ecolor="#2d3748"))
    ax.barh(y - w/2, [rb.focus[g]["mean_lfc"] for g in genes], height=w,
            xerr=[rb.focus[g]["sd"] for g in genes], color=C_HRS, label=name_b,
            error_kw=dict(lw=.8, ecolor="#2d3748"))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{g}\n{focus[g][:38]}" for g in genes], fontsize=7.2)
    ax.invert_yaxis(); ax.axvline(0, color="#4a5568", lw=.9)
    ax.set_xlabel("predicted change", fontsize=9)
    ax.set_title(f"Mechanism genes — {condition_label}", loc="left")
    ax.legend(fontsize=8, frameon=False)
    plt.tight_layout(); plt.show()


# ----------------------------------------------------------------------
# 5. Phase 2: decoder retraining
# ----------------------------------------------------------------------

def plot_training_curve(history):
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ep = np.arange(1, len(history.train_loss) + 1)
    ax.plot(ep, history.train_loss, color=C_PMBCL, lw=1.6, label="training")
    if history.val_loss:
        ax.plot(np.arange(1, len(history.val_loss) + 1), history.val_loss,
                color=C_HRS, lw=1.6, label="held-out (validation)")
        ax.axvline(history.best_epoch, color="#718096", ls="--", lw=1.1)
        ax.text(history.best_epoch, ax.get_ylim()[1] * .92,
                f" best epoch {history.best_epoch}", fontsize=7.6, color="#4a5568")
    ax.set_xlabel("epoch", fontsize=9)
    ax.set_ylabel("error (MSE)", fontsize=9)
    ax.set_yscale("log")
    ax.set_title("Decoder training — validation must come down too", loc="left")
    ax.legend(fontsize=8, frameon=False)
    ax.text(.995, .95, "if validation rises while training falls,\nit is memorising, not learning",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.2, color="#718096")
    plt.tight_layout(); plt.show()


def plot_decoder_evaluation(ev):
    """Did the retrained decoder beat the predictor that ignores CellGemma?"""
    names = list(ev.per_perturbation)
    retr = np.array([ev.per_perturbation[n]["retrained"] for n in names])
    mean = np.array([ev.per_perturbation[n]["meanshift"] for n in names])
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2),
                             gridspec_kw={"width_ratios": [1, 1.15]})

    ax = axes[0]
    lo = float(min(retr.min(), mean.min(), 0)) - .05
    hi = float(max(retr.max(), mean.max())) + .05
    ax.plot([lo, hi], [lo, hi], color="#a0aec0", ls="--", lw=1.1, zorder=0)
    ax.scatter(mean, retr, s=58, c=[C_DOWN if r > m else C_UP for r, m in zip(retr, mean)],
               alpha=.82, edgecolors="white", linewidths=.7, zorder=2)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("mean-shift baseline (ignores CellGemma)", fontsize=9)
    ax.set_ylabel("retrained decoder", fontsize=9)
    ax.set_title("Each dot = one held-out perturbation", loc="left")
    ax.text(.03, .95, "above the line = the\nranking helped",
            transform=ax.transAxes, fontsize=7.8, color=C_DOWN, va="top", weight="bold")
    ax.text(.55, .10, "below the line =\nit did not",
            transform=ax.transAxes, fontsize=7.8, color=C_UP, va="top", weight="bold")

    ax = axes[1]
    d = retr - mean
    order = np.argsort(d)
    ax.barh(np.arange(len(d)), d[order],
            color=[C_DOWN if v > 0 else C_UP for v in d[order]], height=.72)
    ax.axvline(0, color="#4a5568", lw=.9)
    ax.axvline(0.02, color="#2d3748", ls=":", lw=1.2)
    ax.text(0.021, len(d) - .5, " margin bar (0.02)", fontsize=7.4, va="top")
    ax.set_yticks(np.arange(len(d)))
    ax.set_yticklabels([names[i] for i in order], fontsize=7)
    ax.set_xlabel("improvement over the trivial predictor", fontsize=9)
    verdict = "KEEP IT" if ev.worth_keeping else "DO NOT KEEP IT"
    ax.set_title(f"{verdict}   (mean {ev.improvement:+.3f}, "
                 f"won {ev.win_rate*100:.0f}%)", loc="left",
                 color=C_DOWN if ev.worth_keeping else C_UP)
    plt.tight_layout(); plt.show()


def plot_lfc_agreement(sample, model, genes, mean_deltas, max_points=4000):
    """Predicted change vs what actually happened, for one held-out experiment."""
    import torch
    from cglab.reconstruct import build_decoder_features
    from cglab.train_decoder import baseline_from

    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    base = baseline_from(sample.ctrl_expr, genes, mean_deltas)
    residual = np.zeros_like(base)
    up = [g for g in sample.up if g.upper() in gene_to_idx]
    down = [g for g in sample.down if g.upper() in gene_to_idx]
    if up or down:
        feats, ctrl_vals, idxs = build_decoder_features(up, down, gene_to_idx, base)
        with torch.no_grad():
            residual[idxs] = model(torch.from_numpy(feats),
                                   torch.from_numpy(ctrl_vals)).numpy().flatten()
    true_lfc = sample.true_expr - sample.ctrl_expr
    pred_lfc = base + residual - sample.ctrl_expr
    shift_lfc = base - sample.ctrl_expr

    sel = np.arange(len(genes))
    if len(sel) > max_points:
        sel = np.random.default_rng(0).choice(sel, max_points, replace=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharex=True, sharey=True)
    for ax, pred, name in ((axes[0], shift_lfc, "mean-shift baseline"),
                           (axes[1], pred_lfc, "retrained decoder")):
        ax.scatter(true_lfc[sel], pred[sel], s=7, alpha=.3,
                   c="#a0aec0" if "baseline" in name else C_PMBCL, edgecolors="none")
        lim = [float(min(true_lfc.min(), pred.min())), float(max(true_lfc.max(), pred.max()))]
        ax.plot(lim, lim, color="#4a5568", ls="--", lw=1.0)
        r = np.corrcoef(true_lfc, pred)[0, 1]
        ax.set_title(f"{name}  —  Pearson {r:+.3f}", loc="left")
        ax.set_xlabel("what actually happened", fontsize=9)
    axes[0].set_ylabel("what was predicted", fontsize=9)
    fig.suptitle(f"Held-out experiment: {sample.name}", fontsize=11, weight="bold",
                 x=.02, ha="left")
    plt.tight_layout(); plt.show()


print("Plotting helpers loaded.")
'''

SIMULATOR_CODE = r'''
#@title Interactive: what would each hypothesis look like? (no GPU needed) { display-mode: "form" }
import numpy as np
import matplotlib.pyplot as plt

try:
    import ipywidgets as W
    from IPython.display import display
    HAVE_WIDGETS = True
except Exception:
    HAVE_WIDGETS = False


def _simulate(prolif_dep_hrs, ifn_wiring_pmbcl, ifn_wiring_hrs,
              nfkb_dep_hrs, visibility_loss_hrs, condition):
    """A TEACHING model, not CellGemma output.

    It encodes the reasoning behind H1 so you can see what pattern each
    hypothesis predicts BEFORE running the real thing. Nothing here is a
    prediction about biology; it is the hypothesis drawn as a picture.
    """
    if condition == "antiproliferative drug (etoposide / doxorubicin / vincristine)":
        a = {"death_stress": 0.62, "proliferation": -0.55, "antigen_presentation": 0.10,
             "interferon_response": 0.08, "nfkb_survival": -0.30}
        b = {"death_stress": 0.62 * prolif_dep_hrs,
             "proliferation": -0.55 * prolif_dep_hrs,
             "antigen_presentation": 0.10 * (1 - visibility_loss_hrs),
             "interferon_response": 0.08,
             "nfkb_survival": -0.30 + 0.55 * nfkb_dep_hrs}
    elif condition == "interferon-gamma (what nivolumab's effect works through)":
        a = {"death_stress": 0.10, "proliferation": -0.08,
             "antigen_presentation": 0.55 * ifn_wiring_pmbcl,
             "interferon_response": 0.78 * ifn_wiring_pmbcl,
             "nfkb_survival": 0.05}
        b = {"death_stress": 0.10, "proliferation": -0.08,
             "antigen_presentation": 0.55 * ifn_wiring_hrs * (1 - visibility_loss_hrs),
             "interferon_response": 0.78 * ifn_wiring_hrs,
             "nfkb_survival": 0.05 + 0.20 * nfkb_dep_hrs}
    else:  # JAK2 knockdown
        a = {"death_stress": 0.22, "proliferation": -0.18,
             "antigen_presentation": -0.40 * ifn_wiring_pmbcl,
             "interferon_response": -0.70 * ifn_wiring_pmbcl,
             "nfkb_survival": 0.02}
        b = {"death_stress": 0.22, "proliferation": -0.18,
             "antigen_presentation": -0.40 * ifn_wiring_hrs,
             "interferon_response": -0.70 * ifn_wiring_hrs,
             "nfkb_survival": 0.02 + 0.20 * nfkb_dep_hrs}
    return a, b


def hypothesis_simulator(prolif_dep_hrs=0.35, ifn_wiring_pmbcl=0.9, ifn_wiring_hrs=0.45,
                         nfkb_dep_hrs=0.8, visibility_loss_hrs=0.6,
                         condition="antiproliferative drug (etoposide / doxorubicin / vincristine)"):
    a, b = _simulate(prolif_dep_hrs, ifn_wiring_pmbcl, ifn_wiring_hrs,
                     nfkb_dep_hrs, visibility_loss_hrs, condition)
    themes = THEME_ORDER
    x = np.arange(len(themes)); w = .36
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.0),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    ax.bar(x - w/2, [a[t] for t in themes], width=w, color=C_PMBCL, label="PMBCL-like")
    ax.bar(x + w/2, [b[t] for t in themes], width=w, color=C_HRS, label="HRS-like")
    ax.axhline(0, color="#4a5568", lw=.9)
    ax.set_xticks(x); ax.set_xticklabels([THEME_LABELS[t] for t in themes], fontsize=8)
    ax.set_ylim(-1, 1); ax.set_ylabel("predicted change", fontsize=9)
    ax.set_title(condition, loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False, ncol=2, loc="upper right")

    diffs = {t: a[t] - b[t] for t in themes}
    worst = max(diffs, key=lambda t: abs(diffs[t]))
    spread = float(np.mean([abs(v) for v in diffs.values()]))
    ax = axes[1]
    cols = [C_PMBCL if diffs[t] > 0 else C_HRS for t in themes]
    ax.barh(np.arange(len(themes)), [diffs[t] for t in themes], color=cols, height=.6)
    ax.set_yticks(np.arange(len(themes)))
    ax.set_yticklabels([THEME_FLAT[t] for t in themes], fontsize=8)
    ax.invert_yaxis(); ax.axvline(0, color="#4a5568", lw=.9)
    ax.set_xlim(-1, 1); ax.set_xlabel("difference between the halves", fontsize=8.8)
    if spread < 0.06:
        verdict, col = "Looks like H₀: the halves agree", C_DOWN
    else:
        verdict, col = f"Looks like H₁: diverge most on {THEME_LABELS[worst].replace(chr(10),' ')}", C_UP
    ax.set_title(verdict, loc="left", color=col, fontsize=10)
    plt.tight_layout(); plt.show()

    print(f"mean absolute divergence: {spread:.3f}   (under 0.06 reads as agreement)")
    if condition.startswith("interferon"):
        print("Reading this panel: a tall interferon bar means the half CAN receive the")
        print("signal that PD-1 blockade works through. A short one means releasing the")
        print("T-cells is likely to do less there. PD-L1 going UP here is the GOOD sign.")
    elif condition.startswith("antiproliferative"):
        print("Reading this panel: a short death/stress bar with NF-kB still positive is")
        print("Axis A of the hypothesis - that half of the tumour keeps a survival route open.")
    else:
        print("Reading this panel: removing JAK2 should collapse the interferon circuit MORE")
        print("in whichever half depends on interferon rather than on gene amplification.")


if HAVE_WIDGETS:
    display(W.HTML(
        "<div style='background:#edf2f7;border-left:4px solid #2b6cb0;padding:10px 14px;"
        "border-radius:4px;font-size:13px'><b>This is the hypothesis drawn as a picture, "
        "not CellGemma output.</b> Move the sliders to see what pattern each hypothesis "
        "predicts, so you know what to look for in the real results further down.</div>"))
    W.interact(
        hypothesis_simulator,
        condition=W.Dropdown(
            options=["antiproliferative drug (etoposide / doxorubicin / vincristine)",
                     "interferon-gamma (what nivolumab's effect works through)",
                     "JAK2 knockdown (tests why PD-L1 is high)"],
            description="condition:", style={"description_width": "160px"},
            layout=W.Layout(width="620px")),
        prolif_dep_hrs=W.FloatSlider(
            value=.35, min=0, max=1, step=.05, description="HRS reliance on dividing:",
            style={"description_width": "220px"}, layout=W.Layout(width="520px")),
        nfkb_dep_hrs=W.FloatSlider(
            value=.8, min=0, max=1, step=.05, description="HRS reliance on NF-kB:",
            style={"description_width": "220px"}, layout=W.Layout(width="520px")),
        ifn_wiring_pmbcl=W.FloatSlider(
            value=.9, min=0, max=1, step=.05, description="PMBCL interferon wiring intact:",
            style={"description_width": "220px"}, layout=W.Layout(width="520px")),
        ifn_wiring_hrs=W.FloatSlider(
            value=.45, min=0, max=1, step=.05, description="HRS interferon wiring intact:",
            style={"description_width": "220px"}, layout=W.Layout(width="520px")),
        visibility_loss_hrs=W.FloatSlider(
            value=.6, min=0, max=1, step=.05, description="HRS immune-visibility loss:",
            style={"description_width": "220px"}, layout=W.Layout(width="520px")),
    )
else:
    print("ipywidgets unavailable - showing the default scenario instead")
    hypothesis_simulator()
'''

PROMPT_EXPLORER_CODE = r'''
#@title Interactive: see the exact text CellGemma is given { display-mode: "form" }
import numpy as np

from cglab.experiment import mock_universe, synthetic_baseline, synthetic_decoder
from cglab.panel import DOSE_LADDER_UM, EPOCH_COMPONENTS, EXCLUDED_AGENTS, drug, load_smiles
from cglab.prompts import PREAMBLE, build_prompt, wrap_turns

# A throwaway baseline, purely so there is something to format. No GPU, no download.
_genes, _expr = mock_universe(n_genes=2500, seed=1)
_dec = synthetic_decoder(_genes, seed=0)
_base = synthetic_baseline("demo", _genes, _expr, _dec)

print("Drugs available in the panel:")
for name, meta in sorted(load_smiles().items()):
    print(f"  {name:<28} {meta['note']}")
print("\nDeliberately EXCLUDED, and why:")
for name, why in EXCLUDED_AGENTS.items():
    print(f"  {name}: {why.splitlines()[0]} ...")


def show_prompt(drug_name="etoposide", dose_um=0.5, show_full=False):
    d = drug(drug_name, dose_um)
    prompt = build_prompt(d.text(), _base.genes, _base.ctrl_expr, _base.baseline)

    print("=" * 84)
    print("1. FIXED PREAMBLE  (must be word for word; rewording degrades predictions)")
    print("=" * 84)
    print(PREAMBLE)

    print("\n" + "=" * 84)
    print("2. WHAT WE ARE DOING TO THE CELLS")
    print("=" * 84)
    print(d.text())

    src = prompt.split("\nSource: ")[1].split("\n")[0]
    mean = prompt.split("\nMean Global prediction: ")[1].split("\n")[0]
    print("\n" + "=" * 84)
    print(f"3. 'Source:'  -  the {len(src.split())} busiest genes in the untreated cells, "
          "most active first")
    print("=" * 84)
    print(" ".join(src.split()[:30]), "...")

    print("\n" + "=" * 84)
    print(f"4. 'Mean Global prediction:'  -  {len(mean.split())} genes; the average expected "
          "result, as a reference point")
    print("=" * 84)
    print(" ".join(mean.split()[:30]), "...")

    print("\n" + "=" * 84)
    print("5. 'Target: '  -  left blank. This is what the model fills in.")
    print("=" * 84)
    print(f"\nwhole prompt: {len(prompt):,} characters")
    print("wrapped for the model as: <bos><|turn>user\\n...<turn|>\\n<|turn>model\\n")
    print("\nThe reply comes back like:  +MYC +HSPA5 -TOP2A -MKI67 ...")
    print("'+' = more active, '-' = less active, and genes listed EARLIER change MORE.")
    if show_full:
        print("\n" + "=" * 84)
        print("FULL PROMPT")
        print("=" * 84)
        print(prompt)


if HAVE_WIDGETS:
    display(W.HTML(
        "<div style='background:#fffaf0;border-left:4px solid #b7791f;padding:10px 14px;"
        "border-radius:4px;font-size:13px'>CellGemma is <b>not a chatbot</b>. It reads one "
        "fixed layout in which every gene is a single word. Pick a drug and dose to see "
        "exactly what gets sent.</div>"))
    W.interact(
        show_prompt,
        drug_name=W.Dropdown(options=sorted(load_smiles().keys()), value="etoposide",
                             description="drug:", style={"description_width": "90px"}),
        dose_um=W.SelectionSlider(options=[0.05, 0.5, 5.0], value=0.5,
                                  description="dose (uM):",
                                  style={"description_width": "90px"}),
        show_full=W.Checkbox(value=False, description="show the whole prompt"),
    )
else:
    show_prompt()
'''

RESULTS_EXPLORER_CODE = r'''
#@title Interactive: explore every condition you ran { display-mode: "form" }
from cglab.genesets import FOCUS_GENES

for _needed in ("drug_a", "drug_b", "cyto_a", "cyto_b"):
    if _needed not in dir():
        raise RuntimeError(
            f"{_needed!r} is not defined yet. This notebook runs top to bottom - "
            "run Parts 7 and 8 before this cell."
        )

_ALL = {}
for _nm, _rs in (("PMBCL-like", drug_a), ("HRS-like", drug_b)):
    for _r in _rs:
        _ALL[f"{_nm}  |  {_r.label}"] = _r
for _nm, _rs in (("PMBCL-like", cyto_a), ("HRS-like", cyto_b)):
    for _r in _rs:
        _ALL[f"{_nm}  |  {_r.label}"] = _r


def explore(key, view="theme scores"):
    r = _ALL[key]
    print(f"{r.label}   population: {r.population}")
    print(f"decoder: {r.decoder}   repeats: {r.n_samples}   metric: {r.metric}")
    print(f"run-to-run agreement: {r.repro['jaccard_up']:.3f}  "
          f"({'usable' if r.repro['jaccard_up'] > .15 else 'TOO LOW - do not interpret'})")
    print(f"genes called per run (average): {r.repro['mean_genes_called']:.0f}\n")

    if view == "theme scores":
        for n in _order(r.themes):
            print("  " + r.themes[n].summary())
        plot_theme_bars(r, title=f"{r.label} — {r.population}",
                        color=C_PMBCL if "PMBCL" in key else C_HRS)
        plt.tight_layout(); plt.show()
    elif view == "gene-level view":
        plot_gene_volcano(r, FOCUS_GENES)
    elif view == "mechanism genes":
        for g, stats in sorted(r.focus.items(),
                               key=lambda kv: -abs(kv[1]["mean_lfc"])):
            arrow = "UP  " if stats["mean_lfc"] > 0 else "DOWN"
            print(f"  {g:<10} {arrow} {stats['mean_lfc']:+.4f} "
                  f"(sd {stats['sd']:.4f}, called in {stats['fraction_runs_called']*100:.0f}% "
                  f"of runs)   {FOCUS_GENES.get(g,'')}")
    else:
        print("  raw model reply, first repeat:\n")
        print("  " + (r.predictions[0].raw_text[:900] if r.predictions else "(not kept)"))


if HAVE_WIDGETS:
    W.interact(
        explore,
        key=W.Dropdown(options=sorted(_ALL.keys()), description="condition:",
                       style={"description_width": "90px"},
                       layout=W.Layout(width="680px")),
        view=W.ToggleButtons(options=["theme scores", "gene-level view",
                                      "mechanism genes", "raw model reply"],
                             description="view:", style={"description_width": "60px"}),
    )
else:
    explore(sorted(_ALL.keys())[0])
'''

APPLICATIONS_CODE = r'''
#@title Generate the plain-language findings report { display-mode: "form" }
import numpy as np


def findings_report(drug_divs, cyto_divs, drug_a, drug_b, cyto_a, cyto_b,
                    name_a="PMBCL-like", name_b="HRS-like"):
    L = []
    def p(s=""):
        L.append(s)

    p("=" * 84)
    p("FINDINGS  —  hypothesis-generating only, not clinical evidence")
    p("=" * 84)

    # ---- which decoder produced these numbers -----------------------
    p("")
    p("DECODERS USED (quote these wherever the results appear)")
    for arm, res in (("drug arm", drug_a), ("immune-signal arm", cyto_a)):
        note = res[0].decoder_note if res else "(arm not run)"
        p(f"   {arm:<18} {note}")
    if any("retrained" in (r.decoder_note or "") for r in drug_a + cyto_a):
        p("   At least one arm used a decoder trained in Part 7. Its held-out")
        p("   score is part of the result and must be reported with it.")
    else:
        p("   Both arms used shipped decoders, none of which was fitted to")
        p("   lymph-node tissue. These results are off-distribution - say so.")

    # ---- gate 1: did the model answer consistently? -----------------
    all_res = drug_a + drug_b + cyto_a + cyto_b
    worst = min(r.repro["jaccard_up"] for r in all_res)
    p(f"\n0. CAN WE INTERPRET ANYTHING?")
    p(f"   Worst run-to-run agreement: {worst:.3f}  (need > 0.15)")
    if worst <= .15:
        p("   -> NO. The model gave inconsistent answers for at least one condition.")
        p("      Nothing below should be interpreted. Raise the repeat count and")
        p("      re-check the prompt layout before going further.")
        return "\n".join(L)
    p("   -> Yes, agreement is adequate across all conditions.")

    # ---- H0 vs H1 ---------------------------------------------------
    rhos = [d.spearman_lfc for d in drug_divs + cyto_divs]
    med = float(np.median(rhos))
    p(f"\n1. H0 (one shared programme)  vs  H1 (the halves diverge)")
    p(f"   Median agreement between the two halves: {med:+.3f}")
    if med > .8:
        p("   -> Consistent with H0. The two halves respond alike across conditions.")
        p("      Interpretation: a single regimen plausibly covers both components, and")
        p("      there is no divergence to chase. That is a clean, useful negative.")
    else:
        p("   -> Consistent with H1. The halves respond differently.")
        p("      Interpretation: the components are not interchangeable, so a regimen's")
        p("      effect on one does not stand in for its effect on the other.")

    # ---- Axis A -----------------------------------------------------
    p(f"\n2. AXIS A  —  does the chemotherapy backbone cover both halves?")
    anti = [d for d in drug_divs
            if any(k in d.condition for k in ("etoposide", "doxorubicin", "vincristine"))]
    weaker = [d.weaker_population for d in anti if d.weaker_population]
    if not anti:
        p("   No antiproliferative conditions were run.")
    elif not weaker:
        p("   No condition produced a significant death/stress response in either half,")
        p("   so Axis A is untested rather than refuted. Check dose and decoder choice.")
    else:
        from collections import Counter
        cnt = Counter(weaker)
        side, n = cnt.most_common(1)[0]
        p(f"   Weaker death/stress response in: {side}  ({n} of {len(anti)} agents)")
        nfkb = [d.per_theme_difference.get("nfkb_survival", 0) for d in anti]
        p(f"   Mean NF-kB survival difference: {np.mean(nfkb):+.4f}")
        if n > len(anti) / 2:
            p(f"   -> Prediction A1 supported: {side} responds less to the")
            p("      proliferation-targeting agents.")
            p("      MEANING IN PLAIN WORDS: these drugs mostly kill cells that are")
            p("      dividing. If one half divides less, those drugs reach it less well.")
            p("      That half is the biologically plausible source of residual disease")
            p("      - a hypothesis to test at the bench, NOT a statement about any patient.")
        else:
            p("   -> Prediction A1 not supported: no consistent weaker side.")

    # ---- Axis B -----------------------------------------------------
    p(f"\n3. AXIS B  —  can both halves receive the signal PD-1 blockade works through?")
    ifn = [d for d in cyto_divs if "IFNG" in d.condition]
    if not ifn:
        p("   Interferon-gamma was not run; Axis B untested.")
    else:
        d = ifn[0]
        diff_ifn = d.per_theme_difference.get("interferon_response", 0.0)
        diff_vis = d.per_theme_difference.get("antigen_presentation", 0.0)
        p(f"   Interferon circuit difference ({name_a} minus {name_b}): {diff_ifn:+.4f}")
        p(f"   Immune visibility difference:                        {diff_vis:+.4f}")
        ra = next(r for r in cyto_a if "IFNG" in r.label)
        rb = next(r for r in cyto_b if "IFNG" in r.label)
        for nm, r in ((name_a, ra), (name_b, rb)):
            cd = r.focus.get("CD274", {}).get("mean_lfc", float("nan"))
            jak = r.focus.get("JAK2", {}).get("mean_lfc", float("nan"))
            p(f"   {nm:<12} PD-L1 (CD274) {cd:+.4f}   JAK2 {jak:+.4f}")
        if abs(diff_ifn) < 0.02:
            p("   -> Prediction B1 not supported: both halves respond similarly to the")
            p("      interferon signal, i.e. the circuit looks intact in both.")
        else:
            lag = name_b if diff_ifn > 0 else name_a
            p(f"   -> Prediction B1 supported: {lag} responds less to interferon.")
            p("      MEANING IN PLAIN WORDS: PD-1 blockers work by releasing T-cells;")
            p("      released T-cells act on the tumour largely via interferon-gamma. A half")
            p("      that receives that signal poorly is predicted to be less affected by")
            p("      that mechanism. Again: a laboratory hypothesis, not a clinical claim.")
        if diff_vis > 0.02:
            p("   -> Prediction B2 supported: immune visibility is less inducible in the")
            p("      Hodgkin-like half, consistent with known B2M / CIITA disruption.")

    # ---- what to do next -------------------------------------------
    p(f"\n4. WHAT THESE FINDINGS ARE GOOD FOR")
    p("   They are a SHORTLIST for the bench, in priority order:")
    ranked = sorted(drug_divs + cyto_divs,
                    key=lambda d: -max((abs(v) for v in d.per_theme_difference.values()),
                                       default=0))[:5]
    for i, d in enumerate(ranked, 1):
        theme, diff = max(d.per_theme_difference.items(), key=lambda kv: abs(kv[1]))
        p(f"     {i}. {d.condition:<34} diverges most on {theme} ({diff:+.4f})")
    p("\n   Concrete next experiments:")
    p("     - Cell-line pair (e.g. Karpas-1106P vs L-428): viability under each agent")
    p("       at the doses flagged above. Tests Axis A directly.")
    p("     - Both lines +/- interferon-gamma, then flow cytometry for PD-L1 and MHC.")
    p("       Tests Axis B directly, and is a cheap, fast experiment.")
    p("     - JAK2 knockdown in both lines, then repeat the interferon readout.")
    p("       Distinguishes amplification-driven PD-L1 from interferon-driven PD-L1.")
    p("     - If divergence survives all of that, it becomes a reportable finding about")
    p("       the grey-zone spectrum - still not about treatment choice.")

    p(f"\n5. WHAT THESE FINDINGS ARE NOT")
    p("   - Not a prediction of whether any treatment will work.")
    p("   - Not a prediction of survival, response rate, dose, or side effects.")
    p("   - Not evidence about any patient. CellGemma's own documentation forbids")
    p("     clinical use, and its published accuracy (correlation ~0.15-0.6) is far")
    p("     below what a decision would require.")
    p("   - Antibodies (rituximab, nivolumab) were never simulated; the interferon arm")
    p("     is an indirect proxy for one mechanism, not a model of the drug.")
    p("   - Divergence is a transcriptional observation. It is NOT 'relapse risk'.")
    p("\n" + "=" * 84)
    return "\n".join(L)


report = findings_report(drug_divs, cyto_divs, drug_a, drug_b, cyto_a, cyto_b)
print(report)

with open("/content/findings_report.txt", "w") as fh:
    fh.write(report + "\n")
print("\nSaved to /content/findings_report.txt")
'''


def build_cells(bundle_b64: str) -> list[dict]:
    blob_lines = chunked(bundle_b64)
    blob_src = (
        "#@title Install the tested library that ships with this notebook "
        '{ display-mode: "form" }\n'
        "# This is the cglab package from the project, bundled at build time so this\n"
        "# notebook runs on a bare Colab VM with no git remote. It is the same code the\n"
        "# project's 20 offline tests run against - not a retyped copy.\n"
        "import base64, io, pathlib, sys, tarfile\n"
        "\n"
        "_BUNDLE = (\n"
        + "".join(f'    "{ln}"\n' for ln in blob_lines)
        + ")\n"
        "\n"
        "with tarfile.open(fileobj=io.BytesIO(base64.b64decode(_BUNDLE)), mode='r:gz') as tar:\n"
        "    tar.extractall('/content')\n"
        "\n"
        "sys.path.insert(0, '/content/project/src')\n"
        "import cglab\n"
        "print(f'cglab {cglab.__version__} installed')\n"
        "for f in sorted(pathlib.Path('/content/project/src/cglab').glob('*.py')):\n"
        "    print(f'  {f.name:<18} {len(f.read_text().splitlines()):>4} lines')\n"
        "print(\"\\nRead any module with, e.g.:  !sed -n '1,40p' /content/project/src/cglab/scoring.py\")"
    )

    return [
        md(HYPOTHESIS_MD),
        md(
            """
---
# Part 1 — The hypothesis, made visual

These two cells need **no GPU and no model**. Run them first: they explain what the study is
looking for, so that the real numbers later have something to be compared against.
"""
        ),
        code(VIZ_CODE, collapsed=True),
        code("plot_hypothesis_schematic()"),
        md(
            """
### Interactive: what does each hypothesis actually predict?

The sliders below encode the *reasoning* behind H₁ — not CellGemma output. The point is to
see the shape of each prediction before you look at real results, so you are not deciding
after the fact what counts as a finding.

Things worth trying:

- Set **HRS reliance on dividing** to 1.0 and the bars match → that is H₀.
- Drop it to 0.2 while **HRS reliance on NF-κB** stays high → Axis A: a weak death response
  with the survival switch still on.
- Switch to the **interferon-gamma** condition and pull **HRS interferon wiring** down → Axis B:
  the half that cannot hear the signal PD-1 blockade works through.
- Switch to **JAK2 knockdown**: this is the experiment that tells you *why* PD-L1 is high —
  gene amplification, or an active interferon signal.
"""
        ),
        code(SIMULATOR_CODE, collapsed=True),
        md(
            """
---
# Part 2 — How the question is actually put to CellGemma

Still no GPU needed. This shows the exact text the model receives. The layout is fixed:
Google's documentation states that changing it degrades the predictions, so the library
builds it rather than leaving it to be typed by hand.
"""
        ),
        code(blob_src, collapsed=True),
        code(PROMPT_EXPLORER_CODE, collapsed=True),
        md(
            """
---
# Part 3 — GPU setup

From here on a GPU is required.

**Runtime → Change runtime type → A100** (or **L4**).

The weights are **15.46 GB** and Google states the model needs about **18 GB** of GPU memory.
A T4 (16 GB) only works with 4-bit quantisation, which Google documents for demos only and
has not benchmarked — don't publish numbers from it.
"""
        ),
        code(
            """
!nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
"""
        ),
        code(
            """
!pip install -q "transformers>=4.57" "huggingface_hub>=0.26" "safetensors>=0.4" "accelerate>=1.0"
print("done")
"""
        ),
        code(
            """
import torch

print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    gb = p.total_memory / 1e9
    print(f"GPU: {p.name}, {gb:.1f} GB")
    print("Weights need 15.5 GB; Google states ~18 GB total.")
    print("VERDICT:", "full precision should fit" if gb >= 18 else
          "TOO SMALL for full precision - use 4-bit (demo quality only) or a bigger GPU")
else:
    print("No GPU. Runtime -> Change runtime type -> A100 or L4, then re-run from Part 3.")
"""
        ),
        md(
            """
### Download the model (~15.6 GB, once per session)

If the repository asks you to accept terms, open
[huggingface.co/google/cellgemma-e4b](https://huggingface.co/google/cellgemma-e4b), accept,
then run `huggingface_hub.login()` in a cell before this one.
"""
        ),
        code(
            """
from huggingface_hub import snapshot_download

path = snapshot_download("google/cellgemma-e4b")
print("cached at", path)
"""
        ),
        md(
            """
---
# Part 4 — Plumbing check

One prediction, reproducing the example from Google's own model card: **panobinostat**, a
well-characterised HDAC inhibitor. If this returns a list of `+GENE` / `-GENE` tokens, the
prompt layout and the decoder are both working.

**Choosing a decoder matters.** CellGemma outputs only a ranked gene list; a small
dataset-specific network turns it into numbers, and Google states these do not transfer
between experiment types. `tahoe` is the one fitted to single-cell drug screens.
"""
        ),
        code(
            """
import sys
sys.path.insert(0, '/content/project/src')

from cglab.baselines import from_model_controls, n_control_cells
from cglab.decoder import DECODER_NOTES, load_decoder
from cglab.prompts import Drug, build_prompt
from cglab.reconstruct import reconstruct
from cglab.runner import CellGemmaRunner

print("Decoders available, and what each is fitted to:")
for name, note in DECODER_NOTES.items():
    print(f"  {name:<12} {note}")

decoder = load_decoder("tahoe")
print(f"\\nUsing {decoder.name!r}: {decoder.note}")
print(f"Example untreated cells available: {n_control_cells('tahoe')}")

baseline = from_model_controls("tahoe", decoder, cell_idx=0, label="demo baseline")
print(f"Baseline: {len(baseline.genes)} genes, {len(baseline.expressed())} active")

runner = CellGemmaRunner().load()
print("model loaded")
"""
        ),
        code(
            """
# SMILES exactly as printed in Google's model card.
panobinostat = Drug(
    name="Panobinostat",
    smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
    concentration_um=0.5,
)
prompt = build_prompt(panobinostat.text(), baseline.genes,
                      baseline.ctrl_expr, baseline.baseline)
reply = runner.generate_one(prompt)
pred = reconstruct(reply, baseline, decoder)

print("raw reply (first 240 chars):")
print(" ", reply[:240], "...")
print(f"\\ngenes called up: {len(pred.up)}   down: {len(pred.down)}")
print("top 10 up  :", pred.up[:10])
print("top 10 down:", pred.down[:10])
"""
        ),
        md(
            """
---
# Part 5 — Phase 0: does the model recover biology we already know?

**This is the gate on everything else.** CellGemma's published accuracy is modest
(correlation ≈ 0.15–0.6). Before trusting it on a rare lymphoma, check it on drugs whose
effects are textbook.

Four **positive controls** (panobinostat, dexamethasone, bortezomib, ruxolitinib) and two
**inert negative controls**. Each asked 20 times, because the model's answers are random, and
each scored against 2,000 random gene sets matched on activity level.

The pass criteria are fixed **before** any results exist:

1. repeated runs agree (Jaccard > 0.15)
2. ≥ 3 of 4 positive controls move at least one theme significantly
3. negative controls move fewer themes than positive controls
"""
        ),
        code(
            """
from cglab.experiment import run_condition
from cglab.panel import negative_controls, positive_controls

N_SAMPLES = 20   # lower to 8 for a faster first pass
N_PERM = 2000

conditions = [("positive", d) for d in positive_controls(0.5)]
conditions += [("negative", d) for d in negative_controls(0.5)]

cal_results, kinds = [], {}
for kind, d in conditions:
    label = f"{kind}:{d.name}@{d.concentration_um:g}uM"
    print(f"running {label} ...", flush=True)
    r = run_condition(runner, baseline, decoder, d, label,
                      n_samples=N_SAMPLES, n_perm=N_PERM, metric="residual")
    cal_results.append(r); kinds[label] = kind
    print(r.summary(), "\\n")
"""
        ),
        code(
            """
plot_reproducibility(cal_results)
plot_calibration(cal_results, kinds)

import numpy as np
from cglab.genesets import FOCUS_GENES

worst_j = min(r.repro["jaccard_up"] for r in cal_results)
def n_sig(r): return sum(1 for t in r.themes.values() if t.p_empirical <= .05)
pos = [r for r in cal_results if kinds[r.label] == "positive"]
neg = [r for r in cal_results if kinds[r.label] == "negative"]
c1 = worst_j > .15
c2 = sum(1 for r in pos if n_sig(r) >= 1) >= 3
c3 = np.mean([n_sig(r) for r in neg]) < np.mean([n_sig(r) for r in pos])

print("=" * 70)
print(f"1. runs agree            {worst_j:.3f} > 0.15      -> {'PASS' if c1 else 'FAIL'}")
print(f"2. positive controls hit  {sum(1 for r in pos if n_sig(r)>=1)}/4 >= 3        -> {'PASS' if c2 else 'FAIL'}")
print(f"3. negatives < positives  {np.mean([n_sig(r) for r in neg]):.2f} < {np.mean([n_sig(r) for r in pos]):.2f}      -> {'PASS' if c3 else 'FAIL'}")
print("=" * 70)
print("ALL PASSED - proceed." if (c1 and c2 and c3)
      else "CALIBRATION FAILED - do not interpret anything below.")
"""
        ),
        code(
            """
# The strongest positive control, gene by gene.
best = max(pos, key=n_sig)
plot_theme_bars(best, title=f"{best.label}  (positive control)")
plt.tight_layout(); plt.show()
plot_gene_volcano(best, FOCUS_GENES)
"""
        ),
        md(
            """
---
# Part 6 — Phase 1: real starting profiles, from public cell lines

### The problem this solves

Everything up to here used the **example control cells Google ships with the model**. That
proves the plumbing works, and it is not biology. To ask a question about PMBCL and Hodgkin
cells, the starting profiles have to come from PMBCL and Hodgkin cells.

The obvious route — sequence a patient's tumour — runs into the hardest practical problem in
Hodgkin research:

> The cancer cells in a Hodgkin tumour (**HRS cells**) are typically **under 1–2%** of it,
> they are large and fragile, and standard single-cell sequencing destroys most of them.
> Published studies often recover a handful, or none at all.

So we go around it. **Cell lines derived from these cancers decades ago are pure populations
of exactly the cells that are hard to collect.** They are public, they need no patient
material and no ethics approval, and anyone can reproduce the result.

| Group | Lines | Subtype as reported |
|---|---|---|
| **PMBCL** | KARPAS-1106P, U-2940, MedB-1 | primary mediastinal B-cell lymphoma |
| **Hodgkin** | L-428, HDLM-2, SUP-HD1, L-540 | classical Hodgkin, **nodular sclerosis** |
| *(other cHL)* | L-1236, KM-H2 | cHL, not nodular sclerosis — excluded by `--nodular-sclerosis-only` |

KM-H2 is mixed-cellularity cHL, not NScHL. It is labelled that way rather than quietly
folded in, because this case is specifically nodular sclerosis.

### What you give up, stated plainly

1. **A cell line is not a patient.** Decades in a plastic flask select for cells that grow
   well in a flask.
2. **There is no tumour microenvironment.** No T-cells, no macrophages. For the immune arm
   this matters: we are asking what the *cancer cell* does when it sees interferon, not what
   the whole tumour does.
3. **These are bulk measurements, not pooled single cells.** The numbers are put on
   CellGemma's scale below, but it is a conversion, not the same assay.
4. **Your real sample size is the number of cell lines** — three and four — **not the number
   of genes.** The spread across lines is the only error bar bulk data gives you.

### The one check worth doing before spending any GPU time

PMBCL and classical Hodgkin both carry extra copies of a small stretch of chromosome 9
(**9p24.1**) holding `JAK2`, `CD274` (PD-L1) and `PDCD1LG2` (PD-L2). That shared lesion is
the reason a PD-1 drug is plausible for both — it is the premise of the whole study.

So: **if PD-L1 reads as switched off in your profiles, the data is wrong**, and every number
downstream is wasted GPU time. `qc_shared_lesion` checks this first. It is not a test of
amplification — bulk expression cannot prove copy number — it is a test that the data is the
data you think it is.
"""
        ),
        md(
            """
### Getting the matrix

**DepMap** has most of these lines in one file. Download two files yourself from
[depmap.org](https://depmap.org/portal/data_page/?tab=allData) — the portal asks you to
accept their terms, which is your decision to make:

- `OmicsExpressionProteinCodingGenesTPMLogp1.csv` (~500 MB)
- `Model.csv` — turns DepMap's `ACH-…` ids into cell-line names

Upload both to this Colab session, then set the two paths below. **Or leave them as `None`**
to run the same code on invented numbers and see the output shape — the cell works either
way, and says clearly which it did.

Note on the file name: despite saying "Logp1", DepMap ships **log2(TPM + 1)**. Getting that
transform wrong silently compresses every value, so `to_tpm` takes the scale as an explicit
argument and refuses one it does not recognise.
"""
        ),
        code(
            """
DEPMAP_EXPRESSION = None   # e.g. '/content/OmicsExpressionProteinCodingGenesTPMLogp1.csv'
DEPMAP_MODEL      = None   # e.g. '/content/Model.csv'
NSCHL_ONLY        = True   # restrict Hodgkin to nodular-sclerosis-derived lines

import numpy as np
import pandas as pd
from cglab.celllines import (
    PANEL, SHARED_LESION_GENES, find_lines, group_baseline, group_tpm,
    lines_for, parse_gene_label, per_line_baselines, qc_shared_lesion, to_tpm,
)

if DEPMAP_EXPRESSION and DEPMAP_MODEL:
    expr = pd.read_csv(DEPMAP_EXPRESSION, index_col=0)
    genes_measured = [parse_gene_label(c) for c in expr.columns]
    models = pd.read_csv(DEPMAP_MODEL)
    id_col = next(c for c in ('ModelID', 'DepMap_ID') if c in models.columns)
    name_col = next(c for c in ('StrippedCellLineName', 'CellLineName')
                    if c in models.columns)
    id_to_name = dict(zip(models[id_col], models[name_col]))
    labels = [str(id_to_name.get(i, i)) for i in expr.index]
    tpm_all = to_tpm(expr.to_numpy(), 'log2_tpm_plus1')   # NOT log1p
    IS_REAL = True
    print(f'DepMap: {len(labels)} models x {len(genes_measured)} genes')
else:
    rng = np.random.default_rng(0)
    genes_measured = [f'G{i:05d}' for i in range(4000)] + list(SHARED_LESION_GENES)
    labels = [c.name for c in PANEL]
    tpm_all = rng.lognormal(1.0, 1.6, (len(labels), len(genes_measured))) * 3.0
    for g in SHARED_LESION_GENES:          # plant the 9p24.1 block
        tpm_all[:, genes_measured.index(g)] = rng.uniform(80, 400, len(labels))
    IS_REAL = False
    print('NO DATA SUPPLIED - invented numbers, so the output shape is inspectable.')
    print('Set DEPMAP_EXPRESSION and DEPMAP_MODEL above for the real thing.')
"""
        ),
        md(
            """
### Build the two profiles

Two things here are easy to get wrong and are worth naming.

**Averaging happens in TPM space, not log space.** Averaging logs gives a geometric mean,
which quietly shrinks genes that are high in one line and off in another — exactly the genes
that distinguish these two diseases.

**The bulk profile goes through the same `normalise` as single-cell data.** `normalise` is
`counts/total × 10,000` then `log1p`; for a TPM vector that is `TPM/100` then `log1p`.
Routing both through one function is what makes a bulk profile and a pseudobulk profile
comparable instead of *nearly* comparable — there is a test pinning that they agree exactly.
"""
        ),
        code(
            """
GROUPS = {'PMBCL-like': 'PMBCL', 'HRS-like': 'cHL'}
baselines_p1, per_line_p1, group_tpm_p1 = {}, {}, {}

for label, group in GROUPS.items():
    wanted = lines_for(group, nodular_sclerosis_only=(NSCHL_ONLY and group == 'cHL'))
    found, missing = find_lines(labels, wanted)
    print(f'{label}: {len(found)} of {len(wanted)} panel lines present')
    for name in sorted(found):
        print(f'   found   {name}')
    for line in missing:
        print(f'   MISSING {line.name:<14} {line.note}')
    if not found:
        raise SystemExit(f'No {group} lines in this matrix - check the sample labels.')

    by_line = {n: tpm_all[c] for n, c in found.items()}
    group_tpm_p1[label] = group_tpm(by_line, len(genes_measured))
    baselines_p1[label] = group_baseline(by_line, genes_measured, decoder, label)
    per_line_p1[label]  = per_line_baselines(by_line, genes_measured, decoder, label)
    print()

print('Sample size is', {k: len(v) for k, v in per_line_p1.items()},
      'CELL LINES - not genes.')
"""
        ),
        md(
            """
### The 9p24.1 check

If this fails, stop here. Nothing downstream is interpretable.
"""
        ),
        code(
            """
all_ok = True
for label, base in baselines_p1.items():
    chk = qc_shared_lesion(base)
    all_ok &= chk.ok
    print(chk.summary()); print()

print('PASSED - the premise is visible in the data' if all_ok
      else 'FAILED - do not spend GPU time until you understand why')
if not IS_REAL:
    print('(invented data, so this check proves the code, not the biology)')
"""
        ),
        code(
            """
plot_baseline_comparison(baselines_p1, SHARED_LESION_GENES)

if not IS_REAL:
    print('Invented data, so the correlation on the left is meaningless noise.')
    print('On real cell lines expect it to be HIGH - both are B-cell-lineage')
    print('lymphomas. What you read is the scatter off the diagonal, not r.')
"""
        ),
        md(
            """
### Using these instead of the example cells

Parts 8 and 9 default to the shipped control cells. To run them on what you just built,
set `BASE_A` and `BASE_B` from `baselines_p1`, and run the arms again over `per_line_p1` to
get the across-line spread.

Outside this notebook the same thing is one command, which also writes the profiles where
Phase 3 can read them:

```bash
python scripts/phase1_cell_line_baselines.py \\
    --depmap-expression OmicsExpressionProteinCodingGenesTPMLogp1.csv \\
    --depmap-model Model.csv --nodular-sclerosis-only
```
"""
        ),
        md(
            """
---
# Part 7 — Phase 2: train a decoder for lymph-node tissue

### Why this part exists

CellGemma itself only ever outputs a **ranked list of gene names**. The numbers come from a
second, tiny network — the decoder — and **each decoder was fitted to one kind of
experiment.** Google ships twelve:

| Decoder | Fitted to |
|---|---|
| `tahoe`, `emeraldbay`, `sciplex` | drug screens in cancer cell lines |
| `l1000` | a bulk assay — different normalisation entirely |
| `k562`, `rpe1`, `jurkat`, `hepg2` | gene-knockdown screens in those cell lines |
| `norman` | two-gene knockdowns in K562 |
| `parse`, `dong` | immune signals applied to blood immune cells |
| `tisch` | patient tumour samples — nearest to tissue, weakest accuracy (0.28) |

**None of them is lymph-node tissue**, which is where this disease lives. Every arm above
therefore runs slightly off-distribution, and says so. Google's own guidance for a new assay
is to retrain a decoder on a small amount of matched data. The decoders are 12 kB MLPs, so
the fitting is minutes of laptop time — **the expensive part is the data, not the training.**

### What "matched data" means

For each perturbation you need three things:

1. the untreated **control** profile — pseudobulked, protein-coding genes, library-size
   normalised, `log1p`
2. the measured **treated** profile for the same system
3. **CellGemma's own ranked gene list** for that perturbation (one GPU pass each)

The decoder then learns: *given that a gene was ranked 4th in the up-list of a reply with
50 up and 60 down genes, and its baseline activity was x — how much did it actually move in
this assay?*

### The honest test, fixed in advance

A retrained decoder is worth having only if it beats the **mean-shift baseline**: the trivial
predictor that throws CellGemma's answer away and applies the dataset-wide average change.
That is the same comparison in Google's own benchmark table. Two bars, both required:

- **improvement ≥ 0.02** in mean correlation — not a rounding error
- **win rate ≥ 60%** of held-out perturbations — not one lucky experiment carrying the average

Splitting is **by perturbation, never by gene**. Splitting by gene would put the same
experiment on both sides and the score would be meaningless.

> **If it fails, that is a finding.** It means that for this assay CellGemma's ranking carries
> nothing you can decode with the data you have. Report it; do not quietly keep tuning until
> a number goes the right way.
"""
        ),
        code(
            """
# --- DEMONSTRATION DATA ------------------------------------------------
# Synthetic matched data with a KNOWN rank-to-change rule planted in it.
# This proves the training and evaluation code works and that the evaluation
# can tell success from failure. It says NOTHING about biology.
#
# `rank_effect` is the strength of the planted rule. Set it to 0.0 and re-run
# to watch the evaluation correctly refuse to keep the decoder - that is the
# negative control, and it is worth doing once.

from cglab.train_decoder import (
    compute_mean_delta_global, evaluate_decoder, load_decoder_dir,
    make_synthetic_dataset, make_training_tensors, save_decoder,
    split_samples, train_decoder,
)

RANK_EFFECT = 0.9     # set to 0.0 for the negative control

samples, dec_genes = make_synthetic_dataset(
    n_perturbations=80, n_genes=1200, n_called=140,
    rank_effect=RANK_EFFECT, noise=0.12, seed=1,
)
print(f"{len(samples)} matched experiments over {len(dec_genes)} genes")
print("DEMONSTRATION DATA - replace with real matched data before believing anything.\\n")

train_s, val_s, test_s = split_samples(samples, frac_train=.7, frac_val=.15, seed=1)
print(f"split BY PERTURBATION: {len(train_s)} train / {len(val_s)} val / {len(test_s)} test")

# The average shift must come from TRAINING perturbations only - using the test
# ones would leak the answer into the reference point.
mean_deltas = compute_mean_delta_global(train_s, dec_genes)

tensors_train = make_training_tensors(train_s, dec_genes, mean_deltas)
tensors_val = make_training_tensors(val_s, dec_genes, mean_deltas)
print(f"rows to fit on: {len(tensors_train):,} train, {len(tensors_val):,} validation")
print("(one row per gene CellGemma actually named - unnamed genes carry no rank info)")
"""
        ),
        md(
            """
### Using your own data instead

Uncomment and adapt the block below. The only part that needs the GPU is step 2 — getting
CellGemma's ranked list for each of your perturbations.
"""
        ),
        code(
            """
# from cglab.baselines import from_counts, normalise, pseudobulk
# from cglab.prompts import Drug, build_prompt
# from cglab.reconstruct import parse_genes
# from cglab.train_decoder import PerturbationSample, baseline_from
#
# # 1. Your matched measurements. For each perturbation: control cells, treated
# #    cells, and what you did. Process both the same way: pseudobulk -> protein
# #    coding -> library-size normalise -> log1p.
# my_experiments = [
#     # (name, perturbation object, control counts, treated counts)
# ]
#
# # 2. Ask CellGemma for its ranked list for each one (this is the GPU part).
# my_samples = []
# for name, pert, ctrl_counts, treated_counts in my_experiments:
#     ctrl = normalise(pseudobulk(ctrl_counts)).astype("float32")
#     treated = normalise(pseudobulk(treated_counts)).astype("float32")
#     base = baseline_from(ctrl, my_genes, provisional_mean_deltas)
#     prompt = build_prompt(pert.text(), my_genes, ctrl, base)
#     reply = runner.generate_one(prompt)
#     up, down = parse_genes(reply, {g.upper(): i for i, g in enumerate(my_genes)})
#     my_samples.append(PerturbationSample(name, up, down, ctrl, treated))
#
# # 3. From here the cells below work unchanged.
# samples, dec_genes = my_samples, my_genes
#
# NOTE on the chicken-and-egg: the prompt needs a 'Mean Global prediction' built
# from an average shift you do not have yet. Compute a provisional one from your
# control/treated pairs first, generate with it, then recompute it from the
# training split only. Keep the two straight and say which you used.
print("See the commented block above for the real-data path.")
"""
        ),
        code(
            """
model, history = train_decoder(
    tensors_train, tensors_val,
    hidden_dims=[32, 32, 32],   # same shape as Google's, so weights stay compatible
    epochs=300, patience=30, lr=1e-3, seed=0, verbose=True,
)
print("\\n" + history.summary())
plot_training_curve(history)
"""
        ),
        code(
            """
ev = evaluate_decoder(test_s, model, dec_genes, mean_deltas)
print(ev.summary())
plot_decoder_evaluation(ev)

# One held-out experiment in full: predicted change vs what actually happened,
# with the trivial predictor beside it for comparison.
plot_lfc_agreement(test_s[0], model, dec_genes, mean_deltas)
"""
        ),
        code(
            """
# Save in Google's own layout (config.json + weights + mean_delta_global.json),
# so it loads anywhere a shipped decoder does.
out_dir = save_decoder("/content/project/decoders/lymphnode", model, mean_deltas)
print("wrote:", sorted(f.name for f in out_dir.iterdir()))

lymphnode = load_decoder_dir(out_dir, name="lymphnode")
print(f"\\nreloaded as {lymphnode.name!r}")
print(f"genes covered: {len(lymphnode.mean_deltas):,}")

if ev.worth_keeping:
    print("\\nThis decoder cleared both bars. To use it in the arms above, pass")
    print("`lymphnode` wherever `decoder` is passed, and build the baselines")
    print("against it - from_counts(..., decoder=lymphnode, ...).")
    print("Report its held-out numbers every time you use it:")
    print(f"  Pearson {ev.retrained_mean:+.3f} vs mean-shift {ev.meanshift_mean:+.3f}, "
          f"won {ev.win_rate*100:.0f}% of held-out perturbations.")
else:
    print("\\nThis decoder did NOT clear the bars, so it is saved but should not be")
    print("used for results. Keep using the nearest shipped decoder, state that")
    print("limitation plainly, and report this negative result.")

print()
print("Either way, Parts 7 and 8 decide this automatically: they call")
print("choose_decoder(), which uses this decoder only if it cleared both bars")
print("AND covers the genes that arm needs, and prints the reason either way.")
print("NOTE for the demonstration run: the synthetic data above uses invented")
print("gene names, so the overlap check will correctly refuse to swap it in.")
print("That is the guard working, not a failure.")
"""
        ),
        md(
            """
### Where real matched data comes from

In rough order of how quickly you could have it:

1. **Public perturbation data in lymphoma cell lines.** Drug or CRISPR screens with paired
   control and treated profiles in B-cell lymphoma lines. Imperfect — cell lines are not
   lymph node — but a genuine step closer than a pancreatic cancer line, and available now.
2. **Public lymph-node single-cell atlases with a treatment arm.** Closer to tissue, rarer,
   and usually fewer perturbations.
3. **Your own ex vivo experiments.** Biopsy-derived or line-derived cells, treated and
   sequenced. Highest quality, slowest, and the one with ethics and consent requirements.

**How much?** The decoder has roughly 2,300 parameters and trains on one row per named gene,
so a few dozen perturbations already give tens of thousands of rows. The constraint is the
number of *independent perturbations* — that is what the held-out split consumes — not the
number of genes.

### What success and failure each mean

| Outcome | What it means | What to do |
|---|---|---|
| Clears both bars | The ranking carries information this assay can use | Use it in the arms above; report its held-out numbers every time |
| Gain below 0.02 | CellGemma's ranking adds nothing decodable here | Report the negative; keep using the nearest shipped decoder and state the limitation |
| Gain there but inconsistent | A few lucky perturbations carried the average | Get more matched data before trusting it |
| Validation error rises while training error falls | Memorising, not learning | More data, or a smaller network |

This is also the most publishable piece of the whole project: **"we built and evaluated a
lymph-node ExpressionDecoder for CellGemma"** is a methods contribution regardless of which
way the result goes, and a clean negative is a real contribution to a field where they are
under-reported.
"""
        ),
        md(
            """
---
# Part 8 — Phase 3: the chemotherapy arm, both halves of the tumour

Each EPOCH component separately, at three doses, on both cell populations.

### What is simulated, and what is not

| Letter | Drug | Simulated as | Why |
|---|---|---|---|
| E | etoposide | etoposide | as given |
| P | prednisone | **prednisolone** | prodrug — inert until the liver converts it, and there is no liver in a dish |
| O | vincristine | vincristine | as given |
| C | cyclophosphamide | **4-hydroxycyclophosphamide** | same prodrug problem |
| H | doxorubicin | doxorubicin | as given |
| R | rituximab | **not simulated** | an antibody: no small-molecule structure, absent from training data |

### About the baselines

The cell below uses two *different* example control cells as stand-ins for the two
populations. **That is a plumbing demonstration, not biology.** For the real study, supply
your own profiles — see the commented block. Note the practical warning: HRS cells are
typically under 1–2% of a Hodgkin tumour and are destroyed by standard single-cell
sequencing, so single-nucleus sequencing, CD30 enrichment, or cell-line reference profiles
(Karpas-1106P / U-2940 for PMBCL; L-428 / L-1236 / KM-H2 for Hodgkin) are the realistic
routes.
"""
        ),
        code(
            """
NAME_A, NAME_B = "PMBCL-like", "HRS-like"

# --- Which decoder does this arm use? -------------------------------
# If Part 7 produced a decoder that cleared BOTH held-out bars AND covers the
# genes this arm needs, it is used here and its numbers are recorded on every
# result row. Otherwise the shipped decoder is used and the reason is printed.
from cglab.decoder import choose_decoder
from cglab.hub import controls

arm_genes = [g.upper() for g in controls()["tahoe"]["genes"]]

drug_choice = choose_decoder(
    fallback=decoder,
    retrained=globals().get("lymphnode"),
    evaluation=globals().get("ev"),
    required_genes=arm_genes,
    # The shipped control cells need an average shift for EVERY gene, so a
    # retrained decoder has to cover all of them to be usable here. With your
    # OWN data you would use from_counts(), which aligns to the decoder's gene
    # list - there the default 80% is the right bar.
    min_gene_overlap=1.0,
)
print(drug_choice.banner())
drug_decoder = drug_choice.decoder

# --- DEMONSTRATION baselines: two different example control cells ---
base_a = from_model_controls("tahoe", drug_decoder, cell_idx=0, label=NAME_A)
base_b = from_model_controls("tahoe", drug_decoder, cell_idx=1, label=NAME_B)
print("USING EXAMPLE CELLS - plumbing demonstration, not biology.\\n")

# --- REAL STUDY: your own pseudobulk profiles -----------------------
# import numpy as np
# from cglab.baselines import from_counts
# a = np.load("/content/pmbcl.npz")   # 'counts' (cells x genes) and 'genes'
# b = np.load("/content/hrs.npz")
# base_a = from_counts(a["counts"], [str(g) for g in a["genes"]], drug_decoder, NAME_A)
# base_b = from_counts(b["counts"], [str(g) for g in b["genes"]], drug_decoder, NAME_B)

from cglab.genesets import coverage_report
print("How much of each theme this gene list covers:")
for theme, (found, total) in coverage_report(base_a.genes).items():
    flag = "" if found >= total * .6 else "   <- thin, interpret with care"
    print(f"  {theme:<22} {found}/{total}{flag}")
"""
        ),
        code(
            """
from cglab.panel import drug_items
from cglab.scoring import compare_populations

DOSES = (0.05, 0.5, 5.0)     # drop to (0.5,) for a quick first pass
N_SAMPLES_RUN = 20           # drop to 8 for a quick first pass

items = drug_items("tahoe", DOSES)   # the panel; decoder choice is separate
print(f"{len(items)} conditions x 2 populations x {N_SAMPLES_RUN} repeats\\n")

drug_a, drug_b, drug_divs = [], [], []
for k, item in enumerate(items, 1):
    print(f"[{k}/{len(items)}] {item.label}", flush=True)
    ra = run_condition(runner, base_a, drug_decoder, item.perturbation, item.label,
                       n_samples=N_SAMPLES_RUN, n_perm=2000, metric="residual",
                       decoder_choice=drug_choice)
    rb = run_condition(runner, base_b, drug_decoder, item.perturbation, item.label,
                       n_samples=N_SAMPLES_RUN, n_perm=2000, metric="residual",
                       decoder_choice=drug_choice)
    drug_a.append(ra); drug_b.append(rb)
    drug_divs.append(compare_populations(item.label, NAME_A, ra.themes, ra.predictions,
                                         NAME_B, rb.themes, rb.predictions))
print("\\ndone")
"""
        ),
        code(
            """
plot_theme_heatmap(drug_a, drug_b, NAME_A, NAME_B)
plot_divergence(drug_divs)
plot_population_scatter(drug_a, drug_b, NAME_A, NAME_B)
"""
        ),
        code(
            """
# Axis A, close up: the mechanism genes under one antiproliferative agent.
anti = [r.label for r in drug_a if "etoposide" in r.label]
if anti:
    plot_focus_genes(drug_a, drug_b, NAME_A, NAME_B, anti[len(anti)//2], FOCUS_GENES)
"""
        ),
        md(
            """
---
# Part 9 — Phase 4: the immune-signal arm (reported separately)

**Interferon-gamma is the closest this study gets to nivolumab.** The drug itself is an
antibody and cannot be simulated — but its effect reaches the tumour through interferon-gamma
released by the T-cells it unblocks. So the question becomes: *is that wiring intact in both
halves?*

**This arm uses a different decoder** (`parse`, fitted to immune signals on blood immune
cells). Numbers from two decoders are on two different scales and **must never be put in one
ranking**. The library enforces this — `reconstruct()` refuses a mismatched decoder.

Remember the sign convention: **`CD274` (PD-L1) going up is the good sign here.** It is
evidence the circuit works, and in a tumour at TPS 100% being given a PD-1 blocker, high
PD-L1 is the marker that predicts benefit.
"""
        ),
        code(
            """
from cglab.panel import cytokine_items

cyt_shipped = load_decoder("parse")
print(f"{cyt_shipped.name!r}: {cyt_shipped.note}")

cyto_choice = choose_decoder(
    fallback=cyt_shipped,
    retrained=globals().get("lymphnode"),
    evaluation=globals().get("ev"),
    required_genes=[g.upper() for g in controls()["parse"]["genes"]],
    min_gene_overlap=1.0,
)
print()
print(cyto_choice.banner())
cyt_decoder = cyto_choice.decoder

# Rebuild the baselines against THIS decoder - the gene list and average shift differ.
cbase_a = from_model_controls(cyt_decoder.name if cyto_choice.is_retrained else "parse",
                              cyt_decoder, cell_idx=0, label=NAME_A)
cbase_b = from_model_controls(cyt_decoder.name if cyto_choice.is_retrained else "parse",
                              cyt_decoder, cell_idx=1, label=NAME_B)

citems = cytokine_items("parse")   # downloads kg_sentences.json (~31 MB) the first time
print(f"\\n{len(citems)} immune signals: {[i.label.split(':')[1] for i in citems]}\\n")

cyto_a, cyto_b, cyto_divs = [], [], []
for k, item in enumerate(citems, 1):
    print(f"[{k}/{len(citems)}] {item.label}", flush=True)
    ra = run_condition(runner, cbase_a, cyt_decoder, item.perturbation, item.label,
                       n_samples=N_SAMPLES_RUN, n_perm=2000, metric="residual",
                       decoder_choice=cyto_choice)
    rb = run_condition(runner, cbase_b, cyt_decoder, item.perturbation, item.label,
                       n_samples=N_SAMPLES_RUN, n_perm=2000, metric="residual",
                       decoder_choice=cyto_choice)
    cyto_a.append(ra); cyto_b.append(rb)
    cyto_divs.append(compare_populations(item.label, NAME_A, ra.themes, ra.predictions,
                                         NAME_B, rb.themes, rb.predictions))
print("\\ndone")
"""
        ),
        code(
            """
plot_theme_heatmap(cyto_a, cyto_b, NAME_A, NAME_B)
plot_divergence(cyto_divs)

# The headline panel for Axis B: the interferon circuit, gene by gene.
ifn = [r.label for r in cyto_a if "IFNG" in r.label]
if ifn:
    plot_focus_genes(cyto_a, cyto_b, NAME_A, NAME_B, ifn[0], FOCUS_GENES)
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.4), sharey=True)
    plot_theme_bars(next(r for r in cyto_a if "IFNG" in r.label), ax=axes[0],
                    title=f"interferon-gamma — {NAME_A}", color=C_PMBCL)
    plot_theme_bars(next(r for r in cyto_b if "IFNG" in r.label), ax=axes[1],
                    title=f"interferon-gamma — {NAME_B}", color=C_HRS)
    plt.tight_layout(); plt.show()
"""
        ),
        md(
            """
---
# Part 10 — Explore everything you ran

Pick any condition and population, and switch between the theme summary, the gene-level
view, the mechanism genes, and the model's raw reply.

Check in this order: **run-to-run agreement first** (if it is low, nothing else means
anything), then whether a theme beat chance, then the genes behind it.
"""
        ),
        code(RESULTS_EXPLORER_CODE, collapsed=True),
        md(
            """
---
# Part 11 — Findings, in plain language, and what they are good for

The cell below walks the pre-committed decision table from Part 1 and writes out what the
results do and do not support — including an explicit refusal to overstate.
"""
        ),
        code(APPLICATIONS_CODE, collapsed=True),
        md(
            """
### Where findings like these are applied

**1. Prioritising bench work.** The ranked divergence list says which drug, which dose and
which gene to test first. A cell-line viability panel plus one flow-cytometry readout is
cheap and fast; guessing which of 15 conditions to run is not.

**2. Mechanism, not efficacy.** If one half of the tumour is predicted to receive the
interferon signal poorly, that is a *mechanistic* observation about immune visibility. It can
motivate a laboratory experiment and, eventually, a hypothesis in a trial protocol. It is
never a substitute for efficacy evidence, which comes only from trials — for the frontline
PD-1-plus-chemotherapy question in PMBCL those are
[NCT04759586](https://clinicaltrials.gov/study/NCT04759586),
[NCT06188676](https://clinicaltrials.gov/study/NCT06188676), and
[NCT06871007](https://clinicaltrials.gov/study/NCT06871007).

**3. Generalising past one case.** 9p24.1 gain is shared across the whole mediastinal
grey-zone spectrum, and grey-zone lymphoma has no settled treatment standard precisely
because it is neither disease cleanly. A principled way to ask "which component does this
regimen reach?" applies along that entire spectrum.

**4. A reusable method.** Any tumour with two coexisting malignant populations —
transformed follicular lymphoma, Richter transformation, mixed-histology solid tumours —
poses the identical question and can use this pipeline unchanged.

**5. A publishable negative.** If H₀ holds — both halves respond alike — that is a clean,
useful result worth reporting, and it closes the question rather than leaving it open.
"""
        ),
        md(
            """
---
# Part 12 — Take the results home

Everything downstream of generation — scoring, figures, statistics, decoder retraining,
write-up — runs comfortably on a laptop. Only the generation step needed this GPU.
"""
        ),
        code(
            """
import shutil, glob, json, pathlib
from cglab.experiment import RunManifest, coverage_for, new_run_dir, save_run

out = new_run_dir("colab")
manifest = RunManifest(
    run_id=out.name,
    started_utc=out.name.split("-", 1)[1],
    is_mock=False,
    model_id=runner.model_id,
    decoders_used=sorted({drug_choice.name, cyto_choice.name}),
    n_samples=N_SAMPLES_RUN,
    temperature=0.7,
    gene_set_coverage=coverage_for(base_a),
    decoder_provenance={
        "drug_arm": {"decoder": drug_choice.name,
                     "retrained": drug_choice.is_retrained,
                     "reason": drug_choice.reason,
                     "validation": drug_choice.validation},
        "cytokine_arm": {"decoder": cyto_choice.name,
                         "retrained": cyto_choice.is_retrained,
                         "reason": cyto_choice.reason,
                         "validation": cyto_choice.validation},
    },
    notes=("Colab run: Phase 0 calibration + Phase 2 decoder + drug arm + cytokine arm. "
           "Baselines were example control cells unless replaced. "
           "Hypothesis-generating only; not clinical."),
)
save_run(out, manifest, cal_results + drug_a + drug_b + cyto_a + cyto_b)

(out / "divergences.json").write_text(json.dumps([
    {"condition": d.condition, "arm": arm, "population_a": d.population_a,
     "population_b": d.population_b, "per_theme_difference": d.per_theme_difference,
     "spearman": d.spearman_lfc, "weaker_population": d.weaker_population}
    for arm, divs in (("drug", drug_divs), ("cytokine", cyto_divs)) for d in divs
], indent=2) + "\\n")
shutil.copy("/content/findings_report.txt", out / "findings_report.txt")

for f in sorted(out.iterdir()):
    print(f"  {f.name:<24} {f.stat().st_size:>9,} bytes")

archive = shutil.make_archive("/content/cellgemma_results", "zip", out)
print("\\nzipped:", archive)
try:
    from google.colab import files
    files.download(archive)
except Exception as exc:
    print("download manually from the file browser:", exc)
"""
        ),
        md(
            """
---
# Limitations — read before quoting anything from this notebook

**1. No decoder exists for lymph-node tissue.** The twelve shipped decoders cover cancer cell
lines, CRISPR screens in specific lines, blood immune cells, and tumour-microenvironment
cohorts. None is lymph node. `tisch` is nearest and its cross-study correlation is 0.28.
Retraining one on matched data (the project's Phase 2 — a 12 kB network, trainable on a
laptop) is the proper fix and probably the most publishable piece of the work.

**2. HRS cells are brutally hard to collect.** Under 1–2% of a Hodgkin tumour, large, fragile,
and largely destroyed by standard single-cell sequencing. Published studies often recover a
handful or none. A profile built on eight cells is not interpretable, and no downstream
statistics repair that. Single-nucleus sequencing, CD30 enrichment, or cell-line reference
profiles are the realistic routes — and the cell-line route needs no patient material at all,
which is why the project recommends starting there.

**3. The model is random.** Its answers are sampled, so one answer is one coin flip.
Everything here runs 20 repeats and reports run-to-run agreement as a gate. If that
agreement is low, nothing below it means anything.

**4. Two kinds of "change", and only one is right for comparisons.** CellGemma's change from
untreated cells includes a dataset-wide average shift — a fixed per-gene constant, identical
for every condition run with the same decoder. Compare two conditions with it included and
you are partly comparing a constant to itself. In the project's own dry run, with a
deliberately *random* model, the two populations appeared to agree at Spearman **+0.96** and
2 of 10 themes looked significant; scoring the perturbation-specific part instead gave
**+0.16** and 0 of 10. `metric="residual"` is the default everywhere for this reason.

**5. Modest accuracy.** Published Pearson Δ ranges roughly 0.15–0.6 across benchmarks. Useful
for *ranking* ideas. Not close to deciding anything.

**6. Antibodies were never simulated.** Rituximab and nivolumab have no small-molecule
structure and were absent from training. The interferon arm is an indirect proxy for one
mechanism, not a model of the drug.

**7. Doses are screen doses, not blood levels.** A concentration here must lie in the range
the original screens used. A patient's plasma concentration is not a dish concentration.

**8. Divergence is not relapse risk.** The model has no training signal connecting a gene
shift to which cells survive and return. Describe the divergence; stop there.

---

### Sources

- CellGemma inference guide — https://gemma.ai/models/cellgemma/inference/
- Model card and weights — https://huggingface.co/google/cellgemma-e4b
- Hosted demo — https://huggingface.co/spaces/google/cellgemma
- Drug structures — PubChem PUG-REST

> **Research use only.** Google states CellGemma *"must not be used for clinical diagnosis,
> patient care, or medical decision-making."* Nothing in this notebook is evidence about any
> patient.
"""
        ),
    ]


def main() -> int:
    bundle = build_bundle()
    cells = build_cells(bundle)
    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100", "toc_visible": True},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1) + "\n")
    n_code = sum(1 for c in cells if c["cell_type"] == "code")
    n_md = len(cells) - n_code
    print(f"wrote {OUT}")
    print(f"  {len(cells)} cells ({n_md} markdown, {n_code} code)")
    print(f"  bundle: {len(bundle) / 1024:.0f} kB base64")
    print(f"  notebook: {OUT.stat().st_size / 1024:.0f} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
