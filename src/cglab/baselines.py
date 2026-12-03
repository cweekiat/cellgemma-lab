"""Starting points: the untreated cells you compare everything against.

CellGemma always answers a comparative question: "starting from THIS cell,
what changes if I do THAT to it?" So every run needs a baseline profile.

Two ways to get one:

  1. `from_model_controls(...)` - use the example untreated cells Google ships
     with the model. Zero extra data needed. This is how Phase 0 runs.

  2. `from_counts(...)` - build one from your own single-cell data. Note the
     processing order, which is not optional: pseudobulk -> protein-coding
     genes only -> library-size normalise -> log1p.

"Pseudobulk" means: take all the cells of one type and add them together into
a single average profile. Individual cells are too noisy and, importantly,
CellGemma was trained on pooled profiles, not single cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cglab.decoder import LoadedDecoder
from cglab.hub import controls


@dataclass(frozen=True)
class Baseline:
    """An untreated starting profile, aligned to one decoder's gene list."""

    label: str
    genes: list[str]
    ctrl_expr: np.ndarray  # the untreated cells
    baseline: np.ndarray  # untreated + the dataset-wide average shift
    decoder_name: str

    def __post_init__(self) -> None:
        n = len(self.genes)
        if self.ctrl_expr.shape != (n,) or self.baseline.shape != (n,):
            raise ValueError(
                f"Shape mismatch for baseline {self.label!r}: "
                f"{n} genes but arrays {self.ctrl_expr.shape} / {self.baseline.shape}"
            )

    @property
    def gene_to_idx(self) -> dict[str, int]:
        return {g: i for i, g in enumerate(self.genes)}

    def expressed(self) -> list[str]:
        return [g for g, v in zip(self.genes, self.ctrl_expr) if v > 0]


def _mean_shift(genes: list[str], mean_deltas: dict[str, float]) -> np.ndarray:
    missing = [g for g in genes if g not in mean_deltas]
    if missing:
        raise KeyError(
            f"{len(missing)} genes are absent from this decoder's average-shift "
            f"table (first few: {missing[:5]}). Align your data to the decoder's "
            "gene list first - see align_to_decoder()."
        )
    return np.array([mean_deltas[g] for g in genes], dtype=np.float32)


def from_model_controls(
    dataset: str,
    decoder: LoadedDecoder,
    cell_idx: int = 0,
    label: str | None = None,
) -> Baseline:
    """Use one of the example untreated profiles shipped with the model."""
    table = controls()
    if dataset not in table:
        raise ValueError(
            f"No control cells for {dataset!r}. Available: {sorted(table)}"
        )
    entry = table[dataset]
    genes = [g.upper() for g in entry["genes"]]
    n_cells = len(entry["cells"])
    if not -n_cells <= cell_idx < n_cells:
        raise IndexError(f"{dataset!r} has {n_cells} control cells; got cell_idx={cell_idx}")
    ctrl_expr = np.asarray(entry["cells"][cell_idx]["expression"], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + _mean_shift(genes, decoder.mean_deltas))
    return Baseline(
        label=label or f"{dataset}-control-{cell_idx}",
        genes=genes,
        ctrl_expr=ctrl_expr,
        baseline=baseline,
        decoder_name=decoder.name,
    )


def n_control_cells(dataset: str) -> int:
    return len(controls()[dataset]["cells"])


def pseudobulk(counts: np.ndarray, axis: int = 0) -> np.ndarray:
    """Pool many cells into one profile by summing raw counts."""
    return np.asarray(counts, dtype=np.float64).sum(axis=axis)


def normalise(summed_counts: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Library-size normalise, then log1p - matching CellGemma's training."""
    total = float(np.sum(summed_counts))
    if total <= 0:
        raise ValueError("Profile has zero total counts; nothing to normalise.")
    return np.log1p(np.asarray(summed_counts, dtype=np.float64) / total * target_sum)


def align_to_decoder(
    values: np.ndarray,
    genes: list[str],
    decoder: LoadedDecoder,
) -> tuple[np.ndarray, list[str]]:
    """Reorder/subset your genes onto the decoder's gene list.

    Genes the decoder does not know are dropped. Genes it knows but you did not
    measure are filled with zero (treated as 'switched off'), and the count of
    those is worth reporting in any write-up.
    """
    lookup = {g.upper(): float(v) for g, v in zip(genes, values)}
    decoder_genes = sorted(decoder.mean_deltas)
    aligned = np.array([lookup.get(g, 0.0) for g in decoder_genes], dtype=np.float32)
    return aligned, decoder_genes


def from_counts(
    counts: np.ndarray,
    genes: list[str],
    decoder: LoadedDecoder,
    label: str,
    protein_coding: set[str] | None = None,
) -> Baseline:
    """Build a baseline from your own count matrix (cells x genes)."""
    if protein_coding is not None:
        keep = [i for i, g in enumerate(genes) if g.upper() in protein_coding]
        counts = np.asarray(counts)[:, keep]
        genes = [genes[i] for i in keep]
    pooled = pseudobulk(counts)
    expr = normalise(pooled)
    aligned, decoder_genes = align_to_decoder(expr, genes, decoder)
    baseline = np.maximum(0.0, aligned + _mean_shift(decoder_genes, decoder.mean_deltas))
    return Baseline(
        label=label,
        genes=decoder_genes,
        ctrl_expr=aligned,
        baseline=baseline,
        decoder_name=decoder.name,
    )


def bootstrap_pseudobulk(
    counts: np.ndarray,
    rng: np.random.Generator,
    fraction: float = 1.0,
) -> np.ndarray:
    """Resample cells with replacement, then pool.

    Why: one pseudobulk profile has no error bar. Repeating this gives you a
    spread, which is how you show a difference between two cell populations is
    bigger than the noise in your own sample.
    """
    counts = np.asarray(counts)
    n = counts.shape[0]
    take = max(1, int(round(n * fraction)))
    idx = rng.integers(0, n, size=take)
    return counts[idx].sum(axis=0)
