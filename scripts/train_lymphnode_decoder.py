#!/usr/bin/env python3
"""PHASE 2: train an ExpressionDecoder for lymph-node tissue. Runs on a laptop.

Google ships twelve decoders. None of them is lymph-node tissue, which is where
this disease lives, so every arm of this study currently runs off-distribution.
Google's own guidance for a new assay is to retrain a decoder on matched data.
The decoder is a ~12 kB network, so the fitting is minutes - the data is the
hard part.

WHAT YOU NEED: for each perturbation, three things in one .npz --
    ctrl    (n_perturbations x n_genes)  untreated profiles
    treated (n_perturbations x n_genes)  measured treated profiles
    genes   (n_genes,)                   uppercase HGNC symbols
    up      (n_perturbations,) object    CellGemma's up-list, one list per row
    down    (n_perturbations,) object    CellGemma's down-list
    names   (n_perturbations,)           a label per perturbation
Both profile matrices must be processed identically: pseudobulk -> protein
coding -> library-size normalise -> log1p.

Getting `up`/`down` needs one GPU pass per perturbation - see Part 7 of the
Colab notebook, which does the whole thing including that step.

THE BARS, fixed before you look at any result:
    improvement >= 0.02 in mean correlation over the mean-shift baseline, AND
    win rate    >= 60%  of held-out perturbations
Failing them is a finding worth reporting, not a bug to tune away.

Run on your own data:
    python scripts/train_lymphnode_decoder.py --data my_matched_data.npz

Try the machinery with no data at all:
    python scripts/train_lymphnode_decoder.py --demo
    python scripts/train_lymphnode_decoder.py --demo --rank-effect 0   # must FAIL
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cglab.train_decoder import (  # noqa: E402
    PerturbationSample,
    compute_mean_delta_global,
    evaluate_decoder,
    make_synthetic_dataset,
    make_training_tensors,
    save_decoder,
    split_samples,
    train_decoder,
)

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "decoders" / "lymphnode"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data", type=Path, help=".npz of matched measurements")
    src.add_argument("--demo", action="store_true",
                     help="synthetic data with a planted rule - proves the code works")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--rank-effect", type=float, default=0.9,
                    help="demo only: strength of the planted rule; 0 = nothing to learn")
    ap.add_argument("--n-perturbations", type=int, default=80, help="demo only")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args()


def load_npz(path: Path) -> tuple[list[PerturbationSample], list[str]]:
    d = np.load(path, allow_pickle=True)
    required = ("ctrl", "treated", "genes", "up", "down")
    missing = [k for k in required if k not in d]
    if missing:
        raise KeyError(
            f"{path} is missing {missing}. See this script's docstring for the "
            "expected contents."
        )
    genes = [str(g).upper() for g in d["genes"]]
    ctrl, treated = np.asarray(d["ctrl"]), np.asarray(d["treated"])
    if ctrl.shape != treated.shape:
        raise ValueError(f"ctrl {ctrl.shape} and treated {treated.shape} must match")
    if ctrl.shape[1] != len(genes):
        raise ValueError(f"{ctrl.shape[1]} columns but {len(genes)} gene names")
    names = [str(n) for n in d["names"]] if "names" in d else [
        f"pert_{i:03d}" for i in range(ctrl.shape[0])
    ]
    samples = [
        PerturbationSample(
            name=names[i],
            up=[str(g).upper() for g in d["up"][i]],
            down=[str(g).upper() for g in d["down"][i]],
            ctrl_expr=ctrl[i].astype(np.float32),
            true_expr=treated[i].astype(np.float32),
        )
        for i in range(ctrl.shape[0])
    ]
    return samples, genes


def main() -> int:
    args = parse_args()

    if args.demo:
        print("DEMONSTRATION DATA - a planted rank-to-change rule, not biology.")
        print(f"  rank_effect = {args.rank_effect}"
              + ("   (nothing to learn - this run SHOULD fail the bars)"
                 if args.rank_effect == 0 else ""))
        samples, genes = make_synthetic_dataset(
            n_perturbations=args.n_perturbations, n_genes=1200, n_called=140,
            rank_effect=args.rank_effect, noise=0.12, seed=1,
        )
    else:
        samples, genes = load_npz(args.data)
        print(f"Loaded {len(samples)} matched experiments from {args.data}")

    print(f"{len(samples)} perturbations over {len(genes)} genes")
    if len(samples) < 20:
        print("  WARNING: fewer than 20 perturbations. The held-out split will be")
        print("  tiny and the score unstable. Treat any verdict as provisional.")

    # Split BY PERTURBATION. Splitting by gene would put the same experiment on
    # both sides and the score would be meaningless.
    train_s, val_s, test_s = split_samples(samples, 0.7, 0.15, seed=args.seed)
    print(f"split by perturbation: {len(train_s)} train / {len(val_s)} val / "
          f"{len(test_s)} test")
    if not test_s:
        print("  ERROR: no held-out perturbations; cannot evaluate. Need more data.")
        return 2

    # From TRAINING perturbations only - using the rest would leak the answer.
    mean_deltas = compute_mean_delta_global(train_s, genes)

    t_train = make_training_tensors(train_s, genes, mean_deltas)
    t_val = make_training_tensors(val_s, genes, mean_deltas) if val_s else None
    print(f"rows to fit: {len(t_train):,} train"
          + (f", {len(t_val):,} validation" if t_val else ""))

    print("\nTraining ...")
    model, history = train_decoder(
        t_train, t_val, epochs=args.epochs, patience=args.patience,
        seed=args.seed, verbose=not args.quiet,
    )
    print(" ", history.summary())

    print("\nEvaluating on held-out perturbations ...")
    ev = evaluate_decoder(test_s, model, genes, mean_deltas)
    print(ev.summary())

    out = save_decoder(args.out, model, mean_deltas)
    payload = {
        "worth_keeping": bool(ev.worth_keeping),
        "retrained_mean": ev.retrained_mean,
        "meanshift_mean": ev.meanshift_mean,
        "improvement": ev.improvement,
        "improvement_sd": ev.improvement_sd,
        "win_rate": ev.win_rate,
        "n_perturbations": ev.n_perturbations,
        "per_perturbation": ev.per_perturbation,
        "source": "DEMO (synthetic)" if args.demo else str(args.data),
        "n_train": len(train_s),
        "n_val": len(val_s),
    }
    (out / "evaluation.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {out}")
    for f in sorted(out.iterdir()):
        print(f"  {f.name:<24} {f.stat().st_size:>9,} bytes")

    print()
    if ev.worth_keeping:
        print("Use it in an arm:")
        print(f"  python scripts/phase3_two_populations.py --arm drug \\")
        print(f"      --retrained-decoder {out} \\")
        print(f"      --retrained-eval {out / 'evaluation.json'}")
        print("The arm re-checks the bars and the gene overlap, and records the")
        print("decision on every result row.")
    else:
        print("This decoder did not clear its bars, so it is saved but should not")
        print("be used for results. The arms will refuse it, and say why.")
    if args.demo:
        print("\n(DEMO run - these numbers describe a planted rule, not biology.)")
    return 0 if ev.worth_keeping else 1


if __name__ == "__main__":
    raise SystemExit(main())
