"""Scoring predictions, with a proper comparison against chance.

The trap this module exists to avoid: if you pick 20 genes you care about and
average their predicted change, you will always get a number, and that number
will always look like something. The question is whether 20 *random* genes with
similar activity levels would have given you the same number.

So every theme score here comes with:
  - the score itself (average predicted change across the theme's genes)
  - a null distribution from random, activity-matched gene sets
  - a z-score and an empirical p-value against that null
  - the spread across repeated model runs, because the model is random

A theme score without its null is not a result.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from cglab.genesets import GENE_SETS
from cglab.reconstruct import Prediction, values_for

# Which change vector to analyse. 'residual' is the perturbation-specific part
# and is the right default: the alternative silently includes a constant that
# is identical for every condition run with the same decoder.
DEFAULT_METRIC = "residual"


@dataclass(frozen=True)
class ThemeScore:
    name: str
    n_genes: int
    score: float  # mean across replicates
    sd: float  # spread across replicates
    null_mean: float
    null_sd: float
    z: float
    p_empirical: float
    metric: str = DEFAULT_METRIC
    replicate_scores: list[float] = field(default_factory=list)

    @property
    def direction(self) -> str:
        if self.p_empirical > 0.05:
            return "no clear change"
        return "up" if self.score > 0 else "down"

    def summary(self) -> str:
        return (
            f"{self.name:>22}: {self.score:+.4f} (sd {self.sd:.4f}) "
            f"z={self.z:+.2f} p={self.p_empirical:.3f} "
            f"[{self.n_genes} genes] -> {self.direction}"
        )


def _expression_bins(baseline_expr: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Group genes into activity-level bins, so nulls are matched on activity.

    Highly active genes behave differently from quiet ones, so a fair random
    comparison must draw genes of similar activity.
    """
    ranks = np.argsort(np.argsort(baseline_expr))
    return np.minimum((ranks / max(1, len(ranks)) * n_bins).astype(int), n_bins - 1)


def _matched_null(
    lfc: np.ndarray,
    bins: np.ndarray,
    target_idx: np.ndarray,
    rng: np.random.Generator,
    n_perm: int,
) -> np.ndarray:
    """Average change for random gene sets matched on activity bin."""
    wanted = np.bincount(bins[target_idx], minlength=bins.max() + 1)
    by_bin = {b: np.flatnonzero(bins == b) for b in range(bins.max() + 1)}
    out = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        picks: list[int] = []
        for b, k in enumerate(wanted):
            if k == 0:
                continue
            pool = by_bin[b]
            if len(pool) == 0:
                continue
            picks.extend(rng.choice(pool, size=min(k, len(pool)), replace=False).tolist())
        out[i] = float(np.mean(lfc[picks])) if picks else np.nan
    return out


def score_predictions(
    predictions: list[Prediction],
    baseline_expr: np.ndarray,
    gene_sets: dict[str, list[str]] | None = None,
    n_perm: int = 2000,
    seed: int = 0,
    metric: str = DEFAULT_METRIC,
) -> dict[str, ThemeScore]:
    """Score a set of repeated model runs for one condition.

    metric='residual' (default) scores only the perturbation-specific change.
    metric='total_lfc' scores the change from untreated cells, which includes
    the dataset-wide average shift - fine for describing one condition, wrong
    for comparing conditions.
    """
    if not predictions:
        raise ValueError("No predictions to score.")
    gene_sets = gene_sets or GENE_SETS
    genes = predictions[0].genes
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    rng = np.random.default_rng(seed)

    lfc_matrix = np.vstack([values_for(p, metric) for p in predictions])
    mean_lfc = lfc_matrix.mean(axis=0)
    bins = _expression_bins(np.asarray(baseline_expr))

    results: dict[str, ThemeScore] = {}
    for name, members in gene_sets.items():
        idx = np.array(
            [gene_to_idx[g.upper()] for g in members if g.upper() in gene_to_idx],
            dtype=int,
        )
        if idx.size == 0:
            continue
        per_replicate = lfc_matrix[:, idx].mean(axis=1)
        null = _matched_null(mean_lfc, bins, idx, rng, n_perm)
        null = null[~np.isnan(null)]
        score = float(per_replicate.mean())
        null_mean = float(null.mean()) if null.size else 0.0
        null_sd = float(null.std(ddof=1)) if null.size > 1 else 0.0
        z = (score - null_mean) / null_sd if null_sd > 0 else 0.0
        p = (
            float((np.abs(null - null_mean) >= abs(score - null_mean)).sum() + 1)
            / (null.size + 1)
            if null.size
            else 1.0
        )
        results[name] = ThemeScore(
            name=name,
            n_genes=int(idx.size),
            score=score,
            sd=float(per_replicate.std(ddof=1)) if len(per_replicate) > 1 else 0.0,
            null_mean=null_mean,
            null_sd=null_sd,
            z=float(z),
            p_empirical=p,
            metric=metric,
            replicate_scores=[float(v) for v in per_replicate],
        )
    return results


def reproducibility(predictions: list[Prediction], top_k: int = 100) -> dict[str, float]:
    """How much do repeated runs agree with each other?

    If this is low, the model is effectively guessing for your input and no
    downstream number should be trusted. Report it in any write-up.
    """
    if len(predictions) < 2:
        return {"jaccard_up": float("nan"), "jaccard_down": float("nan"), "n_replicates": len(predictions)}

    def pairwise(sets: list[set]) -> float:
        vals = []
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                union = sets[i] | sets[j]
                vals.append(len(sets[i] & sets[j]) / len(union) if union else 0.0)
        return float(np.mean(vals)) if vals else float("nan")

    up = [set(p.up[:top_k]) for p in predictions]
    down = [set(p.down[:top_k]) for p in predictions]
    return {
        "jaccard_up": pairwise(up),
        "jaccard_down": pairwise(down),
        "n_replicates": float(len(predictions)),
        "mean_genes_called": float(np.mean([p.n_called for p in predictions])),
    }


def focus_gene_changes(
    predictions: list[Prediction],
    focus: dict[str, str],
    metric: str = DEFAULT_METRIC,
) -> dict[str, dict[str, float]]:
    """Predicted change for individually important genes, with its spread."""
    genes = predictions[0].genes
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    matrix = np.vstack([values_for(p, metric) for p in predictions])
    out: dict[str, dict[str, float]] = {}
    for gene in focus:
        key = gene.upper()
        if key not in gene_to_idx:
            continue
        col = matrix[:, gene_to_idx[key]]
        called = np.mean([1.0 if key in {g.upper() for g in (p.up + p.down)} else 0.0 for p in predictions])
        out[gene] = {
            "mean_lfc": float(col.mean()),
            "sd": float(col.std(ddof=1)) if col.size > 1 else 0.0,
            "fraction_runs_called": float(called),
        }
    return out


# --------------------------------------------------------------------------
# Comparing two cell populations - the core of the composite-lymphoma question
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Divergence:
    """How differently two cell populations are predicted to react."""

    condition: str
    population_a: str
    population_b: str
    per_theme_difference: dict[str, float]
    spearman_lfc: float
    weaker_population: str | None
    notes: str = ""

    def summary(self) -> str:
        lines = [
            f"{self.condition}: {self.population_a} vs {self.population_b}",
            f"  overall agreement (Spearman): {self.spearman_lfc:+.3f}",
        ]
        for theme, diff in sorted(
            self.per_theme_difference.items(), key=lambda kv: -abs(kv[1])
        ):
            lines.append(f"  {theme:>22}: difference {diff:+.4f}")
        if self.weaker_population:
            lines.append(f"  weaker death/stress response in: {self.weaker_population}")
        return "\n".join(lines)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt((ra**2).sum() * (rb**2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def compare_populations(
    condition: str,
    name_a: str,
    scores_a: dict[str, ThemeScore],
    preds_a: list[Prediction],
    name_b: str,
    scores_b: dict[str, ThemeScore],
    preds_b: list[Prediction],
) -> Divergence:
    """Quantify where two populations are predicted to react differently.

    This only makes sense when BOTH sides used the same decoder. Numbers from
    different decoders are on different scales and must never be subtracted.
    """
    themes = sorted(set(scores_a) & set(scores_b))
    diffs = {t: scores_a[t].score - scores_b[t].score for t in themes}

    metric = next(iter(scores_a.values())).metric if scores_a else DEFAULT_METRIC
    lfc_a = np.vstack([values_for(p, metric) for p in preds_a]).mean(axis=0)
    lfc_b = np.vstack([values_for(p, metric) for p in preds_b]).mean(axis=0)
    rho = _spearman(lfc_a, lfc_b) if lfc_a.shape == lfc_b.shape else float("nan")

    weaker = None
    if "death_stress" in diffs:
        a_sig = scores_a["death_stress"].p_empirical <= 0.05
        b_sig = scores_b["death_stress"].p_empirical <= 0.05
        if a_sig or b_sig:
            weaker = name_a if scores_a["death_stress"].score < scores_b["death_stress"].score else name_b

    note = ""
    if lfc_a.shape != lfc_b.shape:
        note = "Gene lists differ between populations; correlation not computed."
    return Divergence(
        condition=condition,
        population_a=name_a,
        population_b=name_b,
        per_theme_difference=diffs,
        spearman_lfc=rho,
        weaker_population=weaker,
        notes=note,
    )
