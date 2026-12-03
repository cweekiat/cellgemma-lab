#!/usr/bin/env python3
"""PHASE 3: the actual project question.

Take two kinds of cancer cell that live in the same tumour - the PMBCL-like
cells and the Hodgkin-like cells - and ask whether they are predicted to react
differently to the same chemotherapy drug or the same immune signal.

Where they react the same, one treatment plausibly covers both. Where they
react differently, that is a hypothesis worth testing in a laboratory: one half
of the tumour may be less well covered.

Two rules enforced by this script, because breaking them invalidates the result:
  - Both populations must use the SAME decoder. Numbers from different decoders
    are on different scales and must never be subtracted.
  - Drug experiments and immune-signal experiments are reported SEPARATELY,
    for the same reason.

Baselines: by default this uses the example cells shipped with the model for
both arms, which is a plumbing demonstration, not biology. Point --baseline-a
and --baseline-b at your own pseudobulk profiles (.npz with 'counts' and
'genes') to do the real thing.

Run:  python scripts/phase3_two_populations.py --arm drug --n-samples 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cglab.baselines import from_counts, from_model_controls  # noqa: E402
from cglab.decoder import LYMPHOID_DECODERS, choose_decoder, load_decoder  # noqa: E402
from cglab.experiment import (  # noqa: E402
    RunManifest,
    coverage_for,
    mock_universe,
    new_run_dir,
    run_condition,
    save_run,
    synthetic_baseline,
    synthetic_decoder,
)
from cglab.panel import cytokine_items, drug_items, knockdown_items, paired_knockdown_items  # noqa: E402
from cglab.runner import DEFAULT_TEMPERATURE, CellGemmaRunner  # noqa: E402
from cglab.scoring import compare_populations  # noqa: E402

ARMS = {
    "drug": ("tahoe", drug_items),
    "cytokine": ("parse", cytokine_items),
    "knockdown": ("jurkat", knockdown_items),
    "paired": ("norman", paired_knockdown_items),
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--n-samples", type=int, default=20)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--baseline-a", type=Path, help=".npz with 'counts' (cells x genes) and 'genes'")
    ap.add_argument("--baseline-b", type=Path)
    ap.add_argument("--name-a", default="PMBCL-like")
    ap.add_argument("--name-b", default="NScHL-like")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--dry", action="store_true", help="use the mock model (no GPU needed)")
    ap.add_argument(
        "--retrained-decoder", type=Path,
        help="a decoder directory from Phase 2 (scripts/train_lymphnode_decoder.py). "
             "It is used ONLY if it cleared its held-out bars and covers this "
             "arm's genes; otherwise the shipped decoder is used and the reason "
             "is printed.")
    ap.add_argument(
        "--retrained-eval", type=Path,
        help="the evaluation.json written beside that decoder. Without it the "
             "retrained decoder is refused: an unevaluated decoder is not usable.")
    return ap.parse_args()


class _EvalFromJson:
    """Minimal stand-in so choose_decoder can read a saved evaluation."""

    def __init__(self, path: Path):
        d = json.loads(Path(path).read_text())
        self.worth_keeping = bool(d["worth_keeping"])
        self.improvement = float(d["improvement"])
        self.win_rate = float(d["win_rate"])
        self.n_perturbations = int(d["n_perturbations"])
        self.retrained_mean = float(d["retrained_mean"])
        self.meanshift_mean = float(d["meanshift_mean"])


def load_baseline(path: Path | None, decoder, name: str, fallback_cell_idx: int):
    if path is None:
        print(f"  {name}: using example model controls (DEMONSTRATION ONLY, not biology)")
        return from_model_controls(decoder.name, decoder, cell_idx=fallback_cell_idx, label=name)
    data = np.load(path, allow_pickle=True)
    counts, genes = data["counts"], [str(g) for g in data["genes"]]
    print(f"  {name}: {counts.shape[0]} cells x {counts.shape[1]} genes from {path.name}")
    if counts.shape[0] < 50:
        print(f"  WARNING: only {counts.shape[0]} cells. Hodgkin (HRS) cells are")
        print("  notoriously hard to recover by single-cell sequencing. A profile")
        print("  built on a handful of cells is not interpretable - see docs.")
    return from_counts(counts, genes, decoder, label=name)


def main() -> int:
    args = parse_args()
    decoder_name, item_fn = ARMS[args.arm]
    print(f"Arm {args.arm!r} -> decoder {decoder_name!r}")

    if args.dry:
        print("  DRY RUN: synthetic decoder and baselines, no network, no GPU.")
        print("  Every number below is meaningless by construction.")
        genes, expr_a = mock_universe(n_genes=3000, seed=1)
        decoder = synthetic_decoder(genes, name=decoder_name, seed=0)
    else:
        decoder = load_decoder(decoder_name)
    print(f"  {decoder.note}")
    if decoder_name not in LYMPHOID_DECODERS:
        print("  NOTE: this decoder is not from a lymphoid context. Treat results")
        print("  as hypothesis-generating only, and see docs/03-research-plan.md")
        print("  on retraining a decoder for lymph-node tissue (Phase 2).")

    # Which decoder actually gets used, and why - recorded on every result row.
    retrained = None
    if args.retrained_decoder:
        from cglab.train_decoder import load_decoder_dir

        retrained = load_decoder_dir(args.retrained_decoder, name="lymphnode")
    evaluation = _EvalFromJson(args.retrained_eval) if args.retrained_eval else None

    print("\nBaselines:")
    if args.dry:
        rng = np.random.default_rng(7)
        expr_b = (expr_a * rng.lognormal(0, 0.4, len(genes))).astype(np.float32)
        base_a = synthetic_baseline(f"{args.name_a} (fake)", genes, expr_a, decoder)
        base_b = synthetic_baseline(f"{args.name_b} (fake)", genes, expr_b, decoder)
        choice = choose_decoder(fallback=decoder, retrained=retrained,
                                evaluation=evaluation, required_genes=genes)
        print(f"  both synthetic, {len(genes)} genes")
        print()
        print(choice.banner())
        decoder = choice.decoder
    else:
        own_data = bool(args.baseline_a or args.baseline_b)
        probe = load_baseline(args.baseline_a, decoder, args.name_a, 0)
        choice = choose_decoder(
            fallback=decoder, retrained=retrained, evaluation=evaluation,
            required_genes=probe.genes,
            # Shipped control cells need an average shift for every gene; your
            # own data is aligned to the decoder's list, so 80% is the bar there.
            min_gene_overlap=0.8 if own_data else 1.0,
        )
        print()
        print(choice.banner())
        decoder = choice.decoder
        base_a = load_baseline(args.baseline_a, decoder, args.name_a, 0)
        base_b = load_baseline(args.baseline_b, decoder, args.name_b, 1)

    try:
        items = item_fn(decoder_name)
    except Exception as exc:
        if args.dry:
            print(f"\nThis arm needs gene sentences from Hugging Face ({exc.__class__.__name__}).")
            print("Dry runs work offline for --arm drug; the other arms need network access")
            print("to download kg_sentences.json (~31 MB) even in dry mode.")
            return 3
        raise
    print(f"\nConditions to run: {len(items)} x 2 populations x {args.n_samples} repeats")

    if args.dry:
        from cglab.runner import MockRunner

        runner = MockRunner(gene_universe=base_a.genes, seed=0)
        print("  MOCK RUNNER - results are meaningless, plumbing only")
    else:
        runner = CellGemmaRunner(load_in_4bit=args.load_in_4bit).load()

    results, divergences = [], []
    for item in items:
        assert item.decoder == decoder_name, "decoder mismatch within one arm"
        print(f"\n--- {item.label} ---")
        res_a = run_condition(runner, base_a, decoder, item.perturbation,
                              item.label, args.n_samples, args.n_perm,
                              metric="residual", decoder_choice=choice)
        res_b = run_condition(runner, base_b, decoder, item.perturbation,
                              item.label, args.n_samples, args.n_perm,
                              metric="residual", decoder_choice=choice)
        results += [res_a, res_b]
        div = compare_populations(
            item.label, base_a.label, res_a.themes, res_a.predictions,
            base_b.label, res_b.themes, res_b.predictions,
        )
        divergences.append(div)
        print(div.summary())

    print("\n" + "=" * 74)
    print("MOST DIVERGENT CONDITIONS (where the two halves differ most)")
    print("=" * 74)
    ranked = sorted(
        divergences,
        key=lambda d: -max((abs(v) for v in d.per_theme_difference.values()), default=0),
    )
    for d in ranked[:10]:
        theme, diff = max(d.per_theme_difference.items(), key=lambda kv: abs(kv[1]))
        print(f"  {d.condition:>38}  {theme:>22} diff {diff:+.4f}  "
              f"(weaker: {d.weaker_population or 'n/a'})")

    out_dir = new_run_dir(f"phase3-{args.arm}")
    manifest = RunManifest(
        run_id=out_dir.name,
        started_utc=out_dir.name.split("-", 2)[2],
        is_mock=bool(args.dry),
        model_id="MOCK" if args.dry else runner.model_id,
        decoders_used=[choice.name],
        decoder_provenance={"decoder": choice.name, "retrained": choice.is_retrained,
                            "reason": choice.reason, "validation": choice.validation},
        n_samples=args.n_samples,
        temperature=float("nan") if args.dry else DEFAULT_TEMPERATURE,
        gene_set_coverage=coverage_for(base_a),
        notes=(
            f"Phase 3 arm={args.arm}. Own baselines: "
            f"a={bool(args.baseline_a)}, b={bool(args.baseline_b)}. "
            "Hypothesis-generating only; not clinical."
        ),
    )
    save_run(out_dir, manifest, results)
    (out_dir / "divergences.json").write_text(
        json.dumps(
            [
                {
                    "condition": d.condition,
                    "population_a": d.population_a,
                    "population_b": d.population_b,
                    "per_theme_difference": d.per_theme_difference,
                    "spearman": d.spearman_lfc,
                    "weaker_population": d.weaker_population,
                    "notes": d.notes,
                }
                for d in divergences
            ],
            indent=2,
        )
        + "\n"
    )
    print(f"\nResults written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
