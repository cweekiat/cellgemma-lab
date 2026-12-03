#!/usr/bin/env python3
"""PHASE 0: does CellGemma recover biology we already know?

Why this is the first experiment and not an afterthought.

CellGemma's published accuracy is modest - correlations around 0.15 to 0.6
depending on the task. Before trusting it to say something new about a rare
lymphoma, you check whether it says the right thing about drugs whose effects
are already established. If it fails here, nothing downstream is worth running.

The test:
  - Four drugs with strong, well-documented effects (positive controls)
  - Two inert molecules that should do little or nothing (negative controls)
  - Each asked n times, because the model's answers are random
  - Each scored against activity-matched random gene sets

The pass criterion, stated BEFORE seeing results:
  1. Repeated runs must agree with each other (Jaccard > 0.15 on top genes).
  2. At least 3 of 4 positive controls must move at least one theme
     significantly (p <= 0.05).
  3. Negative controls must move FEWER themes than positive controls.

Needs a GPU with about 18 GB. On a 16 GB MacBook Air this will not run - use
Colab. See docs/02-where-to-run.md.

Run:  python scripts/phase0_calibration.py --n-samples 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cglab.baselines import from_model_controls, n_control_cells  # noqa: E402
from cglab.decoder import load_decoder  # noqa: E402
from cglab.experiment import (  # noqa: E402
    RunManifest,
    coverage_for,
    new_run_dir,
    run_condition,
    save_run,
)
from cglab.panel import negative_controls, positive_controls  # noqa: E402
from cglab.runner import DEFAULT_TEMPERATURE, CellGemmaRunner  # noqa: E402

MIN_JACCARD = 0.15
MIN_POSITIVE_HITS = 3


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-samples", type=int, default=20, help="repeats per condition")
    ap.add_argument("--decoder", default="tahoe", help="decoder to use (drug screens: tahoe)")
    ap.add_argument("--cell-idx", type=int, default=0, help="which example control cell")
    ap.add_argument("--dose-um", type=float, default=0.5)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--load-in-4bit", action="store_true", help="fits smaller GPUs; accuracy NOT benchmarked by Google")
    ap.add_argument("--max-new-tokens", type=int, default=8192)
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    print("Loading decoder and baseline...")
    decoder = load_decoder(args.decoder)
    print(f"  decoder {decoder.name!r}: {decoder.note}")
    print(f"  example control cells available: {n_control_cells(args.decoder)}")
    baseline = from_model_controls(args.decoder, decoder, cell_idx=args.cell_idx)
    print(f"  baseline {baseline.label!r}: {len(baseline.genes)} genes, "
          f"{len(baseline.expressed())} active")

    print("\nLoading CellGemma (this downloads ~15.5 GB the first time)...")
    runner = CellGemmaRunner(
        load_in_4bit=args.load_in_4bit, max_new_tokens=args.max_new_tokens
    ).load()
    if args.load_in_4bit:
        print("  WARNING: running 4-bit. Google documents this for demos only and")
        print("  has not benchmarked its accuracy. Do not publish 4-bit numbers.")

    conditions = [("positive", d) for d in positive_controls(args.dose_um)]
    conditions += [("negative", d) for d in negative_controls(args.dose_um)]

    results = []
    kinds: dict[str, str] = {}
    for kind, drug in conditions:
        label = f"{kind}:{drug.name}@{drug.concentration_um:g}uM"
        print(f"\nRunning {label} ({args.n_samples} repeats)...")
        res = run_condition(
            runner=runner,
            baseline=baseline,
            decoder=decoder,
            perturbation=drug,
            label=label,
            n_samples=args.n_samples,
            n_perm=args.n_perm,
            metric="residual",
        )
        kinds[label] = kind
        results.append(res)
        print(res.summary())

    print("\n" + "=" * 74)
    print("PHASE 0 VERDICT")
    print("=" * 74)

    jaccards = [r.repro["jaccard_up"] for r in results]
    worst_j = min(jaccards)
    check_1 = worst_j > MIN_JACCARD
    print(f"\n1. Run-to-run agreement: worst = {worst_j:.3f} "
          f"(need > {MIN_JACCARD}) -> {'PASS' if check_1 else 'FAIL'}")
    if not check_1:
        print("   The model is giving inconsistent answers for this input. Raise")
        print("   --n-samples, and check the prompt layout is exactly right.")

    def n_sig(res) -> int:
        return sum(1 for t in res.themes.values() if t.p_empirical <= 0.05)

    pos = [r for r in results if kinds[r.label] == "positive"]
    neg = [r for r in results if kinds[r.label] == "negative"]
    pos_hits = sum(1 for r in pos if n_sig(r) >= 1)
    check_2 = pos_hits >= MIN_POSITIVE_HITS
    print(f"\n2. Positive controls with a significant theme: {pos_hits}/{len(pos)} "
          f"(need >= {MIN_POSITIVE_HITS}) -> {'PASS' if check_2 else 'FAIL'}")
    for r in pos:
        print(f"   {r.label:>42}: {n_sig(r)} themes moved")

    pos_mean = sum(n_sig(r) for r in pos) / max(1, len(pos))
    neg_mean = sum(n_sig(r) for r in neg) / max(1, len(neg))
    check_3 = neg_mean < pos_mean
    print(f"\n3. Themes moved, positive {pos_mean:.2f} vs negative {neg_mean:.2f} "
          f"-> {'PASS' if check_3 else 'FAIL'}")
    for r in neg:
        print(f"   {r.label:>42}: {n_sig(r)} themes moved")
    if not check_3:
        print("   Inert molecules look as active as real drugs. The pipeline is")
        print("   reading noise. Do not proceed to Phase 1.")

    passed = check_1 and check_2 and check_3
    print("\n" + ("ALL CHECKS PASSED - proceed to Phase 1." if passed
                  else "CALIBRATION FAILED - fix this before any biology."))

    out_dir = new_run_dir("phase0")
    manifest = RunManifest(
        run_id=out_dir.name,
        started_utc=out_dir.name.split("-", 1)[1],
        is_mock=False,
        model_id=runner.model_id,
        decoders_used=[decoder.name],
        n_samples=args.n_samples,
        temperature=DEFAULT_TEMPERATURE,
        gene_set_coverage=coverage_for(baseline),
        notes=(
            f"Phase 0 calibration. 4bit={args.load_in_4bit}. "
            f"checks: agreement={check_1}, positives={check_2}, negatives={check_3}"
        ),
    )
    save_run(out_dir, manifest, results)
    print(f"\nResults written to {out_dir}")
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
