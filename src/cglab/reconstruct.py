"""Turning CellGemma's word output into numbers.

CellGemma replies with something like:

    +MYC +HSPA5 -CDKN1A -TP53 ...

Genes with "+" are predicted to become more active, "-" less active, and the
ORDER matters: genes listed earlier are predicted to change more. The decoder
then converts that ranking into numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from cglab.baselines import Baseline
from cglab.decoder import LoadedDecoder

# The decoder expects a task flag. Index 7 of 8 marks the "mean_global
# residual" task, which is the one this whole pipeline uses.
_TASK_ONE_HOT = [0.0] * 7 + [1.0]


@dataclass(frozen=True)
class Prediction:
    """One prediction, as words and as numbers.

    Two different "change" numbers are kept, and choosing the wrong one will
    quietly ruin a comparison:

    predicted_lfc
        Change from the untreated cells. This INCLUDES the dataset-wide average
        shift, which is the same fixed number for every condition you run with
        a given decoder. Use it to describe one condition on its own.

    predicted_residual
        Change relative to the average-shift reference - i.e. the part that is
        specific to the perturbation you actually asked about. Use this
        whenever you compare conditions or compare cell populations, otherwise
        you are partly comparing a constant to itself and everything will look
        falsely similar.
    """

    raw_text: str
    up: list[str]
    down: list[str]
    predicted_expr: np.ndarray
    predicted_lfc: np.ndarray
    predicted_residual: np.ndarray
    genes: list[str]

    @property
    def n_called(self) -> int:
        return len(self.up) + len(self.down)

    def lfc_series(self) -> dict[str, float]:
        return dict(zip(self.genes, self.predicted_lfc.tolist()))


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    """Split the reply into recognised up- and down-genes, keeping order."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def build_decoder_features(
    up: list[str],
    down: list[str],
    gene_to_idx: dict[str, int],
    baseline_expr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn a ranked gene list into the decoder's input rows.

    Returns (features, control_values, gene_indices). One row per gene the
    model named. The features are, in order: whether it went up, its rank in
    its list, how many genes went up, how many went down, then the task flag.

    Inference and decoder training MUST build these the same way, which is why
    this lives in one place rather than being written out twice.
    """
    feats: list[list[float]] = []
    ctrl_vals: list[float] = []
    idxs: list[int] = []
    for is_up, gene_list in ((1.0, up), (0.0, down)):
        for rank, gene in enumerate(gene_list):
            idx = gene_to_idx[gene]
            feats.append(
                [is_up, float(rank), float(len(up)), float(len(down))] + _TASK_ONE_HOT
            )
            ctrl_vals.append(float(baseline_expr[idx]))
            idxs.append(idx)
    return (
        np.asarray(feats, dtype=np.float32).reshape(-1, len(_TASK_ONE_HOT) + 4),
        np.asarray(ctrl_vals, dtype=np.float32),
        np.asarray(idxs, dtype=np.int64),
    )


def reconstruct(
    text: str,
    baseline: Baseline,
    decoder: LoadedDecoder,
) -> Prediction:
    """Convert one CellGemma reply into predicted activity and change."""
    if decoder.name != baseline.decoder_name:
        raise ValueError(
            f"Decoder mismatch: baseline was built for {baseline.decoder_name!r} "
            f"but you passed {decoder.name!r}. Numbers from different decoders "
            "are not on a comparable scale."
        )
    gene_to_idx = baseline.gene_to_idx
    up, down = parse_genes(text, gene_to_idx)
    residual = np.zeros_like(baseline.baseline)

    if up or down:
        feats, ctrl_vals, idxs = build_decoder_features(
            up, down, gene_to_idx, baseline.baseline
        )
        with torch.no_grad():
            deltas = decoder.module(
                torch.from_numpy(feats), torch.from_numpy(ctrl_vals)
            )
        residual[idxs] = deltas.cpu().numpy().flatten()

    predicted_expr = baseline.baseline + residual
    return Prediction(
        raw_text=text,
        up=up,
        down=down,
        predicted_expr=predicted_expr,
        predicted_lfc=predicted_expr - baseline.ctrl_expr,
        predicted_residual=residual,
        genes=baseline.genes,
    )


def values_for(prediction: Prediction, metric: str) -> np.ndarray:
    """Pick which change vector to analyse. See Prediction's docstring."""
    if metric == "residual":
        return prediction.predicted_residual
    if metric == "total_lfc":
        return prediction.predicted_lfc
    raise ValueError(f"metric must be 'residual' or 'total_lfc', got {metric!r}")
