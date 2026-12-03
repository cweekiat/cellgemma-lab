#!/usr/bin/env python3
"""PHASE 1: build the two starting profiles from public cell-line data.

Runs on a laptop. No GPU, no model download, no patient material.

WHAT THIS REPLACES
    Without it, both arms fall back to the example control cells Google ships
    with CellGemma - which is a plumbing demonstration, not biology. This turns
    the study into one about actual PMBCL and Hodgkin cells.

WHERE THE DATA COMES FROM
    You download one expression matrix yourself. Two supported routes:

    1. DepMap (recommended - has most of these lines in one file).
       https://depmap.org/portal/data_page/?tab=allData
       You need two files from the current release:
         OmicsExpressionProteinCodingGenesTPMLogp1.csv   (expression, ~500 MB)
         Model.csv                                        (names for the ACH ids)
       Download them through the portal yourself: it asks you to accept their
       terms, which is your decision to make, not this script's.

         python scripts/phase1_cell_line_baselines.py \\
             --depmap-expression OmicsExpressionProteinCodingGenesTPMLogp1.csv \\
             --depmap-model Model.csv

    2. Any matrix you already have (GEO, ArrayExpress, your own RNA-seq):

         python scripts/phase1_cell_line_baselines.py \\
             --matrix my_lines.csv --orientation genes-in-rows --scale tpm

    Or see the shape of the output with no data at all:

         python scripts/phase1_cell_line_baselines.py --demo

WHAT YOU GET
    results/phase1-<timestamp>/
      pmbcl.npz, nschl.npz     group profiles -> --baseline-a / --baseline-b
      per_line/<line>.npz      one per cell line -> your error bar
      lesion_check.txt         the 9p24.1 sanity check, in writing
      manifest.json            which lines were found, which were missing, scale

Then:
    python scripts/phase3_two_populations.py --arm drug \\
        --baseline-a results/phase1-<ts>/pmbcl.npz \\
        --baseline-b results/phase1-<ts>/nschl.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cglab.celllines import (  # noqa: E402
    BULK_SCALES,
    NORMALISATION_CAVEAT,
    SHARED_LESION_GENES,
    find_lines,
    group_baseline,
    group_tpm,
    lines_for,
    parse_gene_label,
    per_line_baselines,
    qc_shared_lesion,
    to_tpm,
)
from cglab.experiment import new_run_dir, synthetic_decoder  # noqa: E402

GROUPS = {"pmbcl": "PMBCL", "nschl": "cHL"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--depmap-expression", type=Path,
                     help="DepMap OmicsExpressionProteinCodingGenesTPMLogp1.csv")
    src.add_argument("--matrix", type=Path, help="any expression matrix (csv/tsv)")
    src.add_argument("--demo", action="store_true",
                     help="invented numbers; shows the output shape with no data")
    ap.add_argument("--depmap-model", type=Path,
                    help="DepMap Model.csv - needed to turn ACH ids into line names")
    ap.add_argument("--orientation", choices=("genes-in-rows", "samples-in-rows"),
                    default="genes-in-rows",
                    help="--matrix only: which way round your file is")
    ap.add_argument("--scale", choices=BULK_SCALES, default="tpm",
                    help="--matrix only: what transform the values arrived in")
    ap.add_argument("--nodular-sclerosis-only", action="store_true",
                    help="restrict the Hodgkin group to lines reported as NScHL "
                         "(L-428, HDLM-2, SUP-HD1, L-540)")
    ap.add_argument("--decoder", default="tahoe",
                    help="align to this decoder's gene list. MUST match the arm "
                         "you will run; numbers from two decoders are not comparable.")
    ap.add_argument("--offline-decoder", action="store_true",
                    help="use a synthetic gene list instead of downloading the "
                         "real decoder. For checking the plumbing only.")
    return ap.parse_args()


# ==========================================================================
# Readers. Each returns (matrix [samples x genes] in TPM, genes, labels).
# ==========================================================================


def read_depmap(expr_path: Path, model_path: Path | None):
    import pandas as pd

    if model_path is None:
        raise SystemExit(
            "--depmap-expression needs --depmap-model as well. DepMap labels rows\n"
            "with model ids like 'ACH-000123'; Model.csv is what turns those into\n"
            "cell-line names. Both are on the same download page."
        )
    print(f"Reading {expr_path.name} (this is a large file; give it a minute) ...")
    df = pd.read_csv(expr_path, index_col=0)
    genes = [parse_gene_label(c) for c in df.columns]

    models = pd.read_csv(model_path)
    id_col = next((c for c in ("ModelID", "DepMap_ID") if c in models.columns), None)
    name_col = next(
        (c for c in ("StrippedCellLineName", "CellLineName", "stripped_cell_line_name")
         if c in models.columns),
        None,
    )
    if id_col is None or name_col is None:
        raise SystemExit(
            f"{model_path.name} has columns {list(models.columns)[:8]}... but no\n"
            "recognisable id/name pair. Expected ModelID and StrippedCellLineName."
        )
    id_to_name = dict(zip(models[id_col], models[name_col]))
    labels = [str(id_to_name.get(i, i)) for i in df.index]
    # DepMap ships log2(TPM + 1) despite the file name saying "Logp1".
    return to_tpm(df.to_numpy(), "log2_tpm_plus1"), genes, labels


def read_matrix(path: Path, orientation: str, scale: str):
    import pandas as pd

    sep = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(path, sep=sep, index_col=0)
    if orientation == "genes-in-rows":
        genes = [parse_gene_label(g) for g in df.index]
        labels = [str(c) for c in df.columns]
        values = df.to_numpy().T
    else:
        genes = [parse_gene_label(c) for c in df.columns]
        labels = [str(i) for i in df.index]
        values = df.to_numpy()
    print(f"Read {path.name}: {len(labels)} samples x {len(genes)} genes, scale={scale}")
    return to_tpm(values, scale), genes, labels


def read_demo(decoder):
    """Invented data shaped like the real thing, so the output is inspectable."""
    rng = np.random.default_rng(0)
    genes = sorted(decoder.mean_deltas)[:2500]
    for g in SHARED_LESION_GENES:
        if g not in genes:
            genes.append(g)
    labels = [c.name for c in lines_for("PMBCL") + lines_for("cHL")]
    values = rng.lognormal(1.0, 1.6, size=(len(labels), len(genes))) * 3.0
    # Plant the 9p24.1 block so the QC check has something true to find.
    for g in SHARED_LESION_GENES:
        values[:, genes.index(g)] = rng.uniform(80, 400, size=len(labels))
    return values, genes, labels


# ==========================================================================


def save_baseline(path: Path, tpm: np.ndarray, genes: list[str], label: str) -> None:
    """Write a .npz that phase3's --baseline-* flags read back EXACTLY.

    Those flags call `baselines.from_counts`, which normalises over the whole
    gene list and then aligns to the decoder. So we store the TPM vector over
    the FULL gene list, as one row - not the aligned, already-log1p profile.
    TPM are normalised counts, so from_counts reproduces the same profile this
    script built (TPM/1,000,000 * 10,000 == TPM/100).

    Storing the derived profile instead would be re-normalised a second time on
    load, which silently rescales it - tested in tests/test_pipeline.py.
    """
    tpm = np.asarray(tpm, dtype=np.float64)
    if tpm.shape != (len(genes),):
        raise ValueError(f"{tpm.shape} values but {len(genes)} gene names")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        counts=tpm[None, :],
        genes=np.array(genes, dtype=object),
        label=label,
        scale="TPM over the full measured gene list, one row",
    )


def main() -> int:
    args = parse_args()

    if args.offline_decoder or args.demo:
        rng = np.random.default_rng(0)
        fake_genes = [f"GENE{i:05d}" for i in range(2500)] + list(SHARED_LESION_GENES)
        decoder = synthetic_decoder(fake_genes, name=args.decoder, seed=0)
        print(f"OFFLINE: synthetic gene list for decoder {args.decoder!r}. "
              "Gene names are not real.")
    else:
        from cglab.decoder import load_decoder

        decoder = load_decoder(args.decoder)
        print(f"Aligning to decoder {args.decoder!r}: {decoder.note}")

    if args.demo:
        print("DEMONSTRATION DATA - invented numbers, not measurements.")
        tpm, genes, labels = read_demo(decoder)
    elif args.depmap_expression:
        tpm, genes, labels = read_depmap(args.depmap_expression, args.depmap_model)
    else:
        tpm, genes, labels = read_matrix(args.matrix, args.orientation, args.scale)

    print(f"\nMatrix: {len(labels)} samples x {len(genes)} genes")

    # ---- locate the lines -------------------------------------------------
    out_dir = new_run_dir("phase1")
    found_report: dict[str, dict] = {}
    baselines, per_line_all = {}, {}
    group_tpm_by_key, per_line_tpm = {}, {}

    for key, group in GROUPS.items():
        wanted = lines_for(group, nodular_sclerosis_only=(
            args.nodular_sclerosis_only and group == "cHL"))
        found, missing = find_lines(labels, wanted)
        print(f"\n{group}: {len(found)} of {len(wanted)} panel lines present")
        for name, col in found.items():
            print(f"  found   {name:<14} (column {col})")
        for line in missing:
            print(f"  MISSING {line.name:<14} {line.note}")
        if not found:
            print(f"\nNo {group} lines in this matrix. Nothing to build.")
            print("Check the sample labels - spelling varies between sources, and")
            print("cglab.celllines.CellLine.matches handles the common variants.")
            return 2

        tpm_by_line = {name: tpm[col] for name, col in found.items()}
        group_tpm_by_key[key] = group_tpm(tpm_by_line, len(genes))
        per_line_tpm[key] = tpm_by_line
        baselines[key] = group_baseline(tpm_by_line, genes, decoder, key.upper())
        per_line_all[key] = per_line_baselines(tpm_by_line, genes, decoder, key.upper())
        found_report[key] = {
            "group": group,
            "lines_used": sorted(found),
            "lines_missing": [l.name for l in missing],
            "n_lines": len(found),
            "nodular_sclerosis_only": bool(
                args.nodular_sclerosis_only and group == "cHL"),
        }

    # ---- the sanity check that comes before any GPU time ------------------
    print("\n" + "=" * 74)
    print("9p24.1 CHECK - the lesion both diseases share, and this study's premise")
    print("=" * 74)
    checks, all_ok = [], True
    for key in GROUPS:
        chk = qc_shared_lesion(baselines[key])
        checks.append(chk)
        all_ok &= chk.ok
        print(chk.summary())
        print()

    # ---- write everything out ---------------------------------------------
    for key, gtpm in group_tpm_by_key.items():
        save_baseline(out_dir / f"{key}.npz", gtpm, genes, key.upper())
    for key, by_line in per_line_tpm.items():
        for name, vec in by_line.items():
            safe = name.replace("/", "-")
            save_baseline(out_dir / "per_line" / f"{key}-{safe}.npz",
                          vec, genes, f"{key.upper()}:{name}")

    (out_dir / "lesion_check.txt").write_text(
        "\n\n".join(c.summary() for c in checks) + "\n\n" + NORMALISATION_CAVEAT + "\n"
    )
    (out_dir / "manifest.json").write_text(json.dumps({
        "source": ("DEMO (invented)" if args.demo
                   else str(args.depmap_expression or args.matrix)),
        "scale_in": "log2_tpm_plus1" if args.depmap_expression else args.scale,
        "decoder": decoder.name,
        "offline_decoder": bool(args.offline_decoder or args.demo),
        "n_genes_aligned": len(baselines["pmbcl"].genes),
        "groups": found_report,
        "lesion_check_passed": bool(all_ok),
        "caveat": NORMALISATION_CAVEAT,
        "is_demo": bool(args.demo),
    }, indent=2) + "\n")

    print(f"Written to {out_dir}")
    for f in sorted(out_dir.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(out_dir)!s:<34} {f.stat().st_size:>9,} bytes")

    n_a = found_report["pmbcl"]["n_lines"]
    n_b = found_report["nschl"]["n_lines"]
    print(f"\nYour real sample size is {n_a} and {n_b} CELL LINES - not genes.")
    print("Run the arm on per_line/* as well; the spread across lines is the")
    print("only error bar bulk data gives you.")
    print(f"\n{NORMALISATION_CAVEAT}")

    if not all_ok:
        print("\nThe 9p24.1 check did NOT pass. Do not spend GPU time until you")
        print("understand why - see lesion_check.txt.")
        return 1

    print("\nNext:")
    print(f"  python scripts/phase3_two_populations.py --arm drug \\")
    print(f"      --baseline-a {out_dir / 'pmbcl.npz'} \\")
    print(f"      --baseline-b {out_dir / 'nschl.npz'}")
    if args.demo:
        print("\n(DEMO run - the numbers above are invented.)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
