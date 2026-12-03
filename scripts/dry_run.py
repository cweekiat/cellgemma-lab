#!/usr/bin/env python3
"""Prove the whole pipeline works on your laptop, without the real model.

What this does: makes up a fake gene list, a fake untreated cell, a fake
decoder and a fake model, then runs the complete analysis end to end - prompt
building, repeated sampling, decoding, theme scoring with a chance comparison,
and the two-population comparison that is the point of the project.

What this does NOT do: produce any biological result. Every number printed here
is noise by construction, and the output files are stamped MOCK.

Why it matters: it means that when you get access to a GPU, the only thing left
to change is one line - which runner you use.

Run:  python scripts/dry_run.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cglab.baselines import Baseline  # noqa: E402
from cglab.decoder import ExpressionDecoder, LoadedDecoder  # noqa: E402
from cglab.experiment import (  # noqa: E402
    RunManifest,
    coverage_for,
    mock_universe,
    new_run_dir,
    run_condition,
    save_run,
)
from cglab.genesets import GENE_SETS, coverage_report  # noqa: E402
from cglab.prompts import Drug, build_prompt  # noqa: E402
from cglab.runner import MockRunner  # noqa: E402
from cglab.scoring import compare_populations  # noqa: E402

N_SAMPLES = 12
N_PERM = 500


def fake_decoder(genes: list[str], seed: int = 0) -> LoadedDecoder:
    """A decoder with random weights - correct shape, meaningless numbers."""
    torch.manual_seed(seed)
    module = ExpressionDecoder(input_dim=12, hidden_dims=[32, 32, 32]).eval()
    rng = np.random.default_rng(seed)
    mean_deltas = {g: float(v) for g, v in zip(genes, rng.normal(0, 0.05, len(genes)))}
    return LoadedDecoder(name="tahoe", module=module, mean_deltas=mean_deltas)


def fake_baseline(label: str, genes: list[str], expr: np.ndarray, decoder: LoadedDecoder) -> Baseline:
    shift = np.array([decoder.mean_deltas[g] for g in genes], dtype=np.float32)
    return Baseline(
        label=label,
        genes=genes,
        ctrl_expr=expr.astype(np.float32),
        baseline=np.maximum(0.0, expr + shift).astype(np.float32),
        decoder_name=decoder.name,
    )


def main() -> int:
    print("=" * 74)
    print("DRY RUN - fake model, fake data. No biological meaning whatsoever.")
    print("=" * 74)

    genes, expr_a = mock_universe(n_genes=3000, seed=1)
    rng = np.random.default_rng(7)
    expr_b = (expr_a * rng.lognormal(0, 0.4, len(genes))).astype(np.float32)

    decoder = fake_decoder(genes, seed=0)
    pmbcl = fake_baseline("PMBCL-like (fake)", genes, expr_a, decoder)
    nschl = fake_baseline("NScHL-like (fake)", genes, expr_b, decoder)

    print("\n1. Gene-theme coverage of this gene list")
    for theme, (found, total) in coverage_report(genes).items():
        print(f"   {theme:>22}: {found}/{total} genes present")

    print("\n2. Prompt construction check")
    etoposide = Drug(
        name="etoposide",
        smiles="C[C@@H]1OC[C@@H]2[C@@H](O1)[C@@H]([C@H]([C@@H](O2)O)O)O",
        concentration_um=0.5,
    )
    prompt = build_prompt(etoposide.text(), genes, pmbcl.ctrl_expr, pmbcl.baseline)
    sections = ["\nSource: ", "\nMean Global prediction: ", "\nTarget: "]
    for marker in sections:
        assert marker in prompt, f"prompt is missing the {marker.strip()!r} section"
    order = [prompt.index(marker) for marker in sections]
    assert order == sorted(order), "prompt sections are out of order"
    n_source = len(prompt.split("\nSource: ")[1].split("\n")[0].split())
    print(f"   sections present and in order: {', '.join(m.strip() for m in sections)}")
    print(f"   genes listed under 'Source:': {n_source} (should be <= 1000)")
    print(f"   prompt length: {len(prompt):,} characters")
    print(f"   first 90 chars of preamble: {prompt[:90]}...")

    print("\n3. Running conditions (fake model, repeated sampling)")
    runner = MockRunner(gene_universe=genes, seed=42)
    results = []
    for baseline in (pmbcl, nschl):
        res = run_condition(
            runner=runner,
            baseline=baseline,
            decoder=decoder,
            perturbation=etoposide,
            label="drug:etoposide@0.5uM",
            n_samples=N_SAMPLES,
            n_perm=N_PERM,
            metric="residual",
        )
        results.append(res)
        print("\n" + res.summary())

    print("\n4. Comparing the two cell populations")
    div = compare_populations(
        condition="drug:etoposide@0.5uM",
        name_a=pmbcl.label,
        scores_a=results[0].themes,
        preds_a=results[0].predictions,
        name_b=nschl.label,
        scores_b=results[1].themes,
        preds_b=results[1].predictions,
    )
    print(div.summary())

    print("\n5. Sanity check: the chance comparison should mostly say 'nothing here'")
    n_sig = sum(
        1 for r in results for t in r.themes.values() if t.p_empirical <= 0.05
    )
    n_total = sum(len(r.themes) for r in results)
    print(f"   themes called significant: {n_sig}/{n_total}")
    print("   (with a random model this should be low - that is the point)")

    out_dir = new_run_dir("dryrun")
    manifest = RunManifest(
        run_id=out_dir.name,
        started_utc=out_dir.name.split("-", 1)[1],
        is_mock=True,
        model_id="MOCK (no model loaded)",
        decoders_used=[decoder.name],
        n_samples=N_SAMPLES,
        temperature=float("nan"),
        gene_set_coverage=coverage_for(pmbcl),
        notes="DRY RUN. Fake model and fake decoder weights. Not a result.",
    )
    save_run(out_dir, manifest, results)
    print(f"\n6. Wrote output files to: {out_dir}")
    for f in sorted(out_dir.iterdir()):
        print(f"   {f.name}  ({f.stat().st_size:,} bytes)")

    print("\n" + "=" * 74)
    print("DRY RUN PASSED - the pipeline is wired correctly end to end.")
    print(f"Themes defined: {len(GENE_SETS)}. Swap MockRunner for CellGemmaRunner on a GPU.")
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
