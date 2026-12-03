"""Running a condition end to end, and writing down exactly what was run.

Every result file records the model, the decoder, the dose, the number of
repeats, the temperature, and whether the run was real or a mock. A result you
cannot reconstruct six months later is not a result.
"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from cglab.baselines import Baseline
from cglab.decoder import DECODER_NOTES, LoadedDecoder
from cglab.genesets import FOCUS_GENES, coverage_report
from cglab.prompts import build_prompt, perturbation_text
from cglab.reconstruct import Prediction, reconstruct
from cglab.scoring import (
    ThemeScore,
    focus_gene_changes,
    reproducibility,
    score_predictions,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"


@dataclass
class ConditionResult:
    label: str
    population: str
    decoder: str
    perturbation_text: str
    n_samples: int
    is_mock: bool
    metric: str
    decoder_note: str
    themes: dict[str, ThemeScore]
    repro: dict[str, float]
    focus: dict[str, dict[str, float]]
    predictions: list[Prediction] = field(default_factory=list, repr=False)

    def summary(self) -> str:
        head = (
            f"{self.label}  [{self.population}, decoder={self.decoder}, "
            f"n={self.n_samples}, metric={self.metric}"
            f"{', MOCK' if self.is_mock else ''}]"
        )
        lines = [head]
        if self.decoder_note:
            lines.append(f"  decoder: {self.decoder_note}")
        lines.append(
            f"  run-to-run agreement (Jaccard, up genes): {self.repro['jaccard_up']:.3f}"
        )
        for theme in sorted(self.themes, key=lambda t: -abs(self.themes[t].z)):
            lines.append("  " + self.themes[theme].summary())
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "population": self.population,
            "decoder": self.decoder,
            "perturbation_text": self.perturbation_text,
            "n_samples": self.n_samples,
            "is_mock": self.is_mock,
            "metric": self.metric,
            "decoder_note": self.decoder_note,
            "themes": {k: asdict(v) for k, v in self.themes.items()},
            "reproducibility": self.repro,
            "focus_genes": self.focus,
            "raw_outputs": [p.raw_text for p in self.predictions],
        }


def run_condition(
    runner,
    baseline: Baseline,
    decoder: LoadedDecoder,
    perturbation,
    label: str,
    n_samples: int = 20,
    n_perm: int = 2000,
    seed: int = 0,
    metric: str = "residual",
    decoder_choice=None,
    keep_raw: bool = True,
) -> ConditionResult:
    """Ask the model the same question n times, then score the answers.

    Pass `decoder_choice` (from cglab.decoder.choose_decoder) so that which
    decoder was used - and, if it was one you trained, its held-out numbers -
    is recorded on every result row rather than remembered informally.
    """
    if decoder_choice is not None and decoder_choice.name != decoder.name:
        raise ValueError(
            f"decoder_choice names {decoder_choice.name!r} but you passed "
            f"{decoder.name!r}. Pass decoder_choice.decoder as the decoder."
        )
    text = perturbation_text(perturbation)
    prompt = build_prompt(text, baseline.genes, baseline.ctrl_expr, baseline.baseline)
    replies = runner.generate(prompt, n_samples=n_samples)
    predictions = [reconstruct(r, baseline, decoder) for r in replies]

    themes = score_predictions(
        predictions, baseline.baseline, n_perm=n_perm, seed=seed, metric=metric
    )
    return ConditionResult(
        label=label,
        population=baseline.label,
        decoder=decoder.name,
        perturbation_text=text,
        n_samples=n_samples,
        is_mock=bool(getattr(runner, "is_mock", False)),
        metric=metric,
        decoder_note=(decoder_choice.note() if decoder_choice is not None else ""),
        themes=themes,
        repro=reproducibility(predictions),
        focus=focus_gene_changes(predictions, FOCUS_GENES, metric=metric),
        predictions=predictions if keep_raw else [],
    )


@dataclass
class RunManifest:
    """Provenance for a whole batch of conditions."""

    run_id: str
    started_utc: str
    is_mock: bool
    model_id: str
    decoders_used: list[str]
    n_samples: int
    temperature: float
    python: str = field(default_factory=platform.python_version)
    machine: str = field(default_factory=lambda: f"{platform.system()} {platform.machine()}")
    gene_set_coverage: dict = field(default_factory=dict)
    decoder_provenance: dict = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["decoder_notes"] = {n: DECODER_NOTES.get(n, "") for n in self.decoders_used}
        return d


def new_run_dir(prefix: str = "run") -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS_DIR / f"{prefix}-{stamp}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_run(
    out_dir: Path,
    manifest: RunManifest,
    results: list[ConditionResult],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2) + "\n"
    )
    (out_dir / "conditions.json").write_text(
        json.dumps([r.to_dict() for r in results], indent=2) + "\n"
    )
    _write_theme_table(out_dir / "theme_scores.csv", results)
    _write_focus_table(out_dir / "focus_genes.csv", results)


def _write_theme_table(path: Path, results: list[ConditionResult]) -> None:
    rows = [
        "condition,population,decoder,is_mock,metric,theme,n_genes,score,sd,z,"
        "p_empirical,direction,decoder_provenance"
    ]
    for r in results:
        for name, t in r.themes.items():
            rows.append(
                f"{r.label},{r.population},{r.decoder},{r.is_mock},{r.metric},{name},"
                f"{t.n_genes},{t.score:.6f},{t.sd:.6f},{t.z:.4f},"
                f"{t.p_empirical:.5f},{t.direction},{r.decoder_note}"
            )
    path.write_text("\n".join(rows) + "\n")


def _write_focus_table(path: Path, results: list[ConditionResult]) -> None:
    rows = ["condition,population,gene,mean_lfc,sd,fraction_runs_called,why_it_matters"]
    for r in results:
        for gene, stats in r.focus.items():
            why = FOCUS_GENES.get(gene, "").replace(",", ";")
            rows.append(
                f"{r.label},{r.population},{gene},{stats['mean_lfc']:.6f},"
                f"{stats['sd']:.6f},{stats['fraction_runs_called']:.3f},{why}"
            )
    path.write_text("\n".join(rows) + "\n")


def coverage_for(baseline: Baseline) -> dict:
    return {k: list(v) for k, v in coverage_report(baseline.genes).items()}


def summarise_divergences(divergences) -> str:
    return "\n\n".join(d.summary() for d in divergences)


def synthetic_decoder(genes: list[str], name: str = "tahoe", seed: int = 0) -> LoadedDecoder:
    """A decoder with the right shape and random weights - offline testing only.

    Lets --dry runs exercise the full pipeline with no network access and no
    model download. The numbers it produces are meaningless by construction.
    """
    import torch

    from cglab.decoder import ExpressionDecoder

    torch.manual_seed(seed)
    module = ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32]).eval()
    rng = np.random.default_rng(seed)
    mean_deltas = {g: float(v) for g, v in zip(genes, rng.normal(0, 0.05, len(genes)))}
    return LoadedDecoder(name=name, module=module, mean_deltas=mean_deltas)


def synthetic_baseline(
    label: str, genes: list[str], expr: np.ndarray, decoder: LoadedDecoder
) -> Baseline:
    """Wrap a fake expression profile as a Baseline - offline testing only."""
    shift = np.array([decoder.mean_deltas[g] for g in genes], dtype=np.float32)
    return Baseline(
        label=label,
        genes=genes,
        ctrl_expr=expr.astype(np.float32),
        baseline=np.maximum(0.0, expr + shift).astype(np.float32),
        decoder_name=decoder.name,
    )


def mock_universe(n_genes: int = 4000, seed: int = 0) -> tuple[list[str], np.ndarray]:
    """A fake gene list and activity profile, for offline testing only."""
    from cglab.genesets import FOCUS_GENES as FG
    from cglab.genesets import GENE_SETS

    rng = np.random.default_rng(seed)
    real = sorted({g for genes in GENE_SETS.values() for g in genes} | set(FG))
    filler = [f"GENE{i:05d}" for i in range(max(0, n_genes - len(real)))]
    genes = real + filler
    expr = np.abs(rng.lognormal(mean=0.0, sigma=1.0, size=len(genes))).astype(np.float32)
    return genes, expr
