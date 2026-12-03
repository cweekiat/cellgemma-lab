"""PHASE 1: build the two starting profiles from public lymphoma cell lines.

THE PROBLEM THIS SOLVES
-----------------------
Every run needs a profile of untreated cells for each half of the tumour. The
obvious route - sequence a patient's tumour - runs straight into the hardest
practical problem in Hodgkin lymphoma research: the cancer cells (HRS cells)
are typically under 1-2% of the tumour, they are large and fragile, and
standard single-cell sequencing destroys most of them. Published studies often
recover a handful, or none.

So we sidestep it. Cell lines derived FROM those cancers decades ago are pure
populations of exactly the cells that are hard to collect, they are public,
they need no patient material and no ethics approval, and anyone can reproduce
the result. You lose patient specificity. You gain a study that runs.

WHAT YOU GIVE UP, STATED PLAINLY
--------------------------------
1. A cell line is not a patient. Decades in a plastic flask select for cells
   that grow well in a flask.
2. There is no tumour microenvironment. No T-cells, no macrophages, no
   scaffolding. For the immune arm this matters: we are asking what the CANCER
   cell does when it sees interferon, not what the whole tumour does.
3. These are bulk measurements, not pooled single cells. The numbers are put
   on CellGemma's scale below, but it is a conversion, not the same assay.
   Say so in any write-up.
4. The real sample size is the NUMBER OF CELL LINES, not the number of genes.
   Four lines is four. Treat the spread across lines as the error bar - that is
   what `per_line_baselines` is for.

WHY BOTH GROUPS BELONG IN ONE STUDY
-----------------------------------
PMBCL and classical Hodgkin lymphoma both carry extra copies of a small stretch
of chromosome 9 (9p24.1) holding JAK2, CD274 (PD-L1) and PDCD1LG2 (PD-L2).
That shared lesion is the reason a PD-1 drug is plausible for both, and it is
the thing the whole study hangs on. `qc_shared_lesion` checks it is visible in
the profiles you built, BEFORE any model call. If those genes are silent in
your matrix, something is wrong with the data, not with the hypothesis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from cglab.baselines import Baseline, _mean_shift, align_to_decoder, normalise
from cglab.decoder import LoadedDecoder

# ==========================================================================
# The panel
# ==========================================================================


@dataclass(frozen=True)
class CellLine:
    """One public cell line, and what it honestly is."""

    name: str
    group: str  # "PMBCL" or "cHL"
    subtype: str  # histological subtype as reported, or "not specified"
    aliases: tuple[str, ...] = ()
    note: str = ""

    @property
    def is_nodular_sclerosis(self) -> bool:
        """Only true where the source is explicitly reported as NScHL."""
        return "nodular sclerosis" in self.subtype

    def matches(self, label: str) -> bool:
        want = _norm(label)
        return want == _norm(self.name) or any(want == _norm(a) for a in self.aliases)


def _norm(s: str) -> str:
    """Collapse the many spellings of a cell-line name to one key.

    'KARPAS-1106P', 'Karpas 1106P' and 'KARPAS1106P' are the same line, and
    matrices from different sources spell it all three ways.
    """
    return re.sub(r"[^A-Z0-9]", "", str(s).upper())


#: PMBCL lines. Small panel because there are genuinely few of them.
PMBCL_LINES: tuple[CellLine, ...] = (
    CellLine(
        "KARPAS-1106P", "PMBCL", "primary mediastinal B-cell lymphoma",
        aliases=("KARPAS1106P", "K1106P", "KARPAS 1106P"),
        note="The most widely used PMBCL model. Carries 9p24.1 gain.",
    ),
    CellLine(
        "U-2940", "PMBCL", "primary mediastinal B-cell lymphoma",
        aliases=("U2940",),
        note="PMBCL line with a JAK2/9p24.1 lesion.",
    ),
    CellLine(
        "MEDB-1", "PMBCL", "primary mediastinal B-cell lymphoma",
        aliases=("MEDB1", "MED-B1", "MEDB 1"),
        note="PMBCL line. Not present in every public expression set.",
    ),
)

#: Classical Hodgkin lines. Several are explicitly nodular-sclerosis derived,
#: which is the subtype in this case; the rest are other cHL subtypes and are
#: labelled as such rather than quietly folded in.
CHL_LINES: tuple[CellLine, ...] = (
    CellLine(
        "L-428", "cHL", "classical Hodgkin, nodular sclerosis",
        aliases=("L428",),
        note="Standard cHL model, nodular-sclerosis derived. 9p24.1 amplified.",
    ),
    CellLine(
        "HDLM-2", "cHL", "classical Hodgkin, nodular sclerosis",
        aliases=("HDLM2",),
        note="Nodular-sclerosis derived, T-cell-like phenotype. 9p24.1 amplified.",
    ),
    CellLine(
        "SUP-HD1", "cHL", "classical Hodgkin, nodular sclerosis",
        aliases=("SUPHD1",),
        note="Nodular-sclerosis derived.",
    ),
    CellLine(
        "L-1236", "cHL", "classical Hodgkin, not specified",
        aliases=("L1236",),
        note="From the blood of a cHL patient. Subtype not consistently reported "
             "- included as cHL, not as NScHL.",
    ),
    CellLine(
        "KM-H2", "cHL", "classical Hodgkin, mixed cellularity",
        aliases=("KMH2",),
        note="Mixed-cellularity cHL, not nodular sclerosis. Include only if you "
             "want cHL broadly rather than NScHL specifically.",
    ),
    CellLine(
        "L-540", "cHL", "classical Hodgkin, nodular sclerosis",
        aliases=("L540", "L-540CY", "L540CY"),
        note="Nodular-sclerosis derived, T-cell phenotype.",
    ),
)

PANEL: tuple[CellLine, ...] = PMBCL_LINES + CHL_LINES

#: Genes the whole hypothesis rests on: the 9p24.1 block shared by both
#: diseases. Checked by qc_shared_lesion before any model call.
SHARED_LESION_GENES = ("JAK2", "CD274", "PDCD1LG2")

NORMALISATION_CAVEAT = (
    "Profiles were built from BULK cell-line expression converted onto "
    "CellGemma's scale (TPM -> per-10,000 -> log1p). CellGemma was trained on "
    "pooled single-cell profiles. The scales are matched; the assays are not. "
    "State this as a limitation."
)


def lines_for(group: str, nodular_sclerosis_only: bool = False) -> tuple[CellLine, ...]:
    """The panel for one group, optionally restricted to NScHL-derived lines."""
    picked = tuple(c for c in PANEL if c.group == group)
    if not picked:
        raise ValueError(
            f"No lines for group {group!r}. Groups: {sorted({c.group for c in PANEL})}"
        )
    if nodular_sclerosis_only:
        picked = tuple(c for c in picked if c.is_nodular_sclerosis)
        if not picked:
            raise ValueError(
                f"No nodular-sclerosis-derived lines in group {group!r}. PMBCL has "
                "no histological subtype in this sense - pass this flag for cHL only."
            )
    return picked


def find_lines(
    sample_labels: list[str],
    wanted: tuple[CellLine, ...],
) -> tuple[dict[str, int], list[CellLine]]:
    """Locate wanted lines among a matrix's sample labels.

    Returns the column index for each line found, and the lines that were not
    found. Missing lines are normal - no public set carries all of them - but
    they must be reported, not silently dropped.
    """
    found: dict[str, int] = {}
    missing: list[CellLine] = []
    for line in wanted:
        hit = next((i for i, lab in enumerate(sample_labels) if line.matches(lab)), None)
        if hit is None:
            missing.append(line)
        else:
            found[line.name] = hit
    return found, missing


# ==========================================================================
# Putting bulk expression onto CellGemma's scale
# ==========================================================================

#: DepMap ships log2(TPM + 1). Other sources ship plain TPM, or log1p of it.
BULK_SCALES = ("log2_tpm_plus1", "tpm", "log1p_tpm")


def to_tpm(values: np.ndarray, scale: str) -> np.ndarray:
    """Undo whatever transform a public matrix arrived in, back to plain TPM."""
    v = np.asarray(values, dtype=np.float64)
    if scale == "tpm":
        out = v
    elif scale == "log2_tpm_plus1":
        out = np.power(2.0, v) - 1.0
    elif scale == "log1p_tpm":
        out = np.expm1(v)
    else:
        raise ValueError(f"Unknown scale {scale!r}. Expected one of {BULK_SCALES}.")
    return np.maximum(0.0, out)


def parse_gene_label(label: str) -> str:
    """'TSPAN6 (7105)' -> 'TSPAN6'. DepMap appends Entrez ids to symbols."""
    return str(label).split("(")[0].strip().upper()


# ==========================================================================
# Building baselines
# ==========================================================================


def baseline_from_tpm(
    tpm: np.ndarray,
    genes: list[str],
    decoder: LoadedDecoder,
    label: str,
) -> Baseline:
    """Put a TPM vector on CellGemma's scale and align it to a decoder.

    This deliberately calls the SAME `normalise` that single-cell data goes
    through in `baselines.from_counts`, rather than doing its own arithmetic.
    The two agree exactly: `normalise` is counts/total * 10,000 then log1p, and
    for a TPM vector (total = 1,000,000) that is TPM/100 then log1p. Routing
    both through one function is what makes a bulk profile and a pseudobulk
    profile comparable instead of nearly comparable.

    Order matters and matches `from_counts`: normalise over the WHOLE measured
    gene list first, then subset to the decoder's genes. Normalising after
    subsetting would rescale each profile by how much of it the decoder happens
    to cover, which differs between datasets.
    """
    expr = normalise(tpm)
    aligned, decoder_genes = align_to_decoder(expr, genes, decoder)
    baseline = np.maximum(0.0, aligned + _mean_shift(decoder_genes, decoder.mean_deltas))
    return Baseline(
        label=label,
        genes=decoder_genes,
        ctrl_expr=aligned,
        baseline=baseline,
        decoder_name=decoder.name,
    )


def group_tpm(tpm_by_line: dict[str, np.ndarray], n_genes: int) -> np.ndarray:
    """Average TPM across the lines in a group.

    Averaging happens in TPM space, not log space. Averaging logs gives a
    geometric mean, which quietly shrinks genes that are high in one line and
    off in another - exactly the genes that distinguish these diseases.
    """
    if not tpm_by_line:
        raise ValueError("No cell lines supplied.")
    stack = np.vstack([np.asarray(v, dtype=np.float64) for v in tpm_by_line.values()])
    if stack.shape[1] != n_genes:
        raise ValueError(f"{stack.shape[1]} columns but {n_genes} gene names")
    return stack.mean(axis=0)


def group_baseline(
    tpm_by_line: dict[str, np.ndarray],
    genes: list[str],
    decoder: LoadedDecoder,
    label: str,
) -> Baseline:
    """One profile for a group, averaged across its lines (see group_tpm)."""
    return baseline_from_tpm(group_tpm(tpm_by_line, len(genes)), genes, decoder, label)


def per_line_baselines(
    tpm_by_line: dict[str, np.ndarray],
    genes: list[str],
    decoder: LoadedDecoder,
    label_prefix: str,
) -> list[Baseline]:
    """One baseline per cell line - this is your error bar.

    Bulk data cannot be bootstrapped over cells, so the honest spread is the
    one across independent cell lines. Run the arm on each of these and a
    difference between groups has something to be compared against.
    """
    return [
        baseline_from_tpm(v, genes, decoder, f"{label_prefix}:{name}")
        for name, v in tpm_by_line.items()
    ]


# ==========================================================================
# Sanity check before spending any GPU time
# ==========================================================================


@dataclass(frozen=True)
class LesionCheck:
    """Whether the 9p24.1 genes are actually visible in a profile."""

    label: str
    values: dict[str, float]
    detected: tuple[str, ...]
    missing_from_matrix: tuple[str, ...]

    @property
    def ok(self) -> bool:
        """At least PD-L1 and JAK2 present and switched on.

        Not a test of amplification - bulk expression cannot prove copy number.
        It is a test that the data is the data you think it is.
        """
        return all(g in self.detected for g in ("CD274", "JAK2"))

    def summary(self) -> str:
        lines = [f"9p24.1 check - {self.label}"]
        for g in SHARED_LESION_GENES:
            if g in self.missing_from_matrix:
                lines.append(f"  {g:<10} absent from the matrix")
            else:
                v = self.values[g]
                mark = "on " if g in self.detected else "OFF"
                lines.append(f"  {g:<10} {v:7.3f}  [{mark}]")
        lines.append(
            "  -> consistent with the shared lesion"
            if self.ok
            else "  -> WARNING: the genes this study is built on look silent. "
                 "Check the matrix, the gene names and the scale before going on."
        )
        return "\n".join(lines)


def qc_shared_lesion(baseline: Baseline, threshold: float = 0.1) -> LesionCheck:
    """Are JAK2, CD274 and PDCD1LG2 switched on in this profile?

    Run this before any GPU work. If PD-L1 reads as silent in a tumour typed at
    100% PD-L1, the profile is wrong and every downstream number is wasted.
    """
    idx = baseline.gene_to_idx
    values, detected, missing = {}, [], []
    for g in SHARED_LESION_GENES:
        if g not in idx:
            missing.append(g)
            continue
        v = float(baseline.ctrl_expr[idx[g]])
        values[g] = v
        if v > threshold:
            detected.append(g)
    return LesionCheck(
        label=baseline.label,
        values=values,
        detected=tuple(detected),
        missing_from_matrix=tuple(missing),
    )
