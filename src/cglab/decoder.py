"""The ExpressionDecoder: stage 2 of CellGemma.

Plain words: CellGemma itself only outputs a *ranked list* of genes that go up
or down (e.g. "+MYC -CDKN1A ..."). It does not output numbers. The decoder is a
tiny translator network (about 12 kB) that turns that ranked list into actual
numbers - predicted gene activity, and the change from the untreated starting
point.

The important catch: each decoder was fitted to one specific kind of experiment.
Google's own documentation says decoders do not transfer between experiment
types. Using the wrong one gives numbers that look fine and mean nothing.

The class below is Google's published architecture, reproduced so that the
pretrained weights load correctly. Do not "improve" it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn

from cglab.hub import MODEL_ID, load_hf_json

# Which decoder suits which situation. Read this before choosing.
DECODER_NOTES: dict[str, str] = {
    "tahoe": "Single-cell drug screens in cancer cell lines. Best available choice for small molecules.",
    "l1000": "BULK L1000 assay. Different normalisation - do not mix with single-cell work.",
    "emeraldbay": "Single-cell small-molecule screen.",
    "sciplex": "Single-cell small-molecule screen (sci-Plex).",
    "k562": "CRISPR knockdown in K562 leukaemia cells.",
    "rpe1": "CRISPR knockdown in RPE1 retinal epithelial cells. Not lymphoid.",
    "jurkat": "CRISPR knockdown in Jurkat T-cells. The most lymphoid context available.",
    "hepg2": "CRISPR knockdown in HepG2 liver cells. Not lymphoid.",
    "norman": "Combinatorial (two-gene) CRISPR in K562. Use for paired knockdowns.",
    "parse": "Cytokine stimulation of human PBMCs (blood immune cells).",
    "dong": "Cytokine stimulation of PBMC subsets.",
    "tisch": "Patient tumour microenvironment cohorts. Closest to tissue, but weakest scores.",
}

LYMPHOID_DECODERS = ("jurkat", "parse", "dong", "tisch")


@dataclass(frozen=True)
class LoadedDecoder:
    """A decoder plus the average shift that belongs to it."""

    name: str
    module: "ExpressionDecoder"
    mean_deltas: dict[str, float]

    @property
    def note(self) -> str:
        return DECODER_NOTES.get(self.name, "No note recorded for this decoder.")


class ExpressionDecoder(nn.Module):
    """Google's published MLP decoder (architecture must match the weights).

    Args:
        input_dim: Size of the input feature vector (12 for all shipped decoders).
        hidden_dims: Hidden layer widths.
        max_exp_arg: Clamp on the exponent to avoid overflow.
    """

    def __init__(self, input_dim: int, hidden_dims: list[int], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers, d = [self.bn0], input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps, ctrl = 1e-6, control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def load_decoder(name: str) -> LoadedDecoder:
    """Download and load one pretrained decoder, with its average shift table."""
    import safetensors.torch
    from huggingface_hub import hf_hub_download

    if name not in DECODER_NOTES:
        raise ValueError(
            f"Unknown decoder {name!r}. Available: {', '.join(sorted(DECODER_NOTES))}"
        )
    cfg = load_hf_json(f"decoders/{name}/config.json")
    module = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    weights = hf_hub_download(MODEL_ID, f"decoders/{name}/model.safetensors")
    module.load_state_dict(safetensors.torch.load_file(weights))
    mean_deltas = {
        k.upper(): float(v)
        for k, v in load_hf_json(f"decoders/{name}/mean_delta_global.json").items()
    }
    return LoadedDecoder(name=name, module=module.eval(), mean_deltas=mean_deltas)


# ==========================================================================
# Choosing between a shipped decoder and one you retrained (Phase 2)
# ==========================================================================

# A retrained decoder is only a drop-in replacement if it actually covers the
# genes this run needs. Below this overlap it is a different gene universe and
# swapping it in would silently align your data to almost nothing.
MIN_GENE_OVERLAP = 0.80


@dataclass(frozen=True)
class DecoderChoice:
    """Which decoder a run used, and the evidence for using it.

    This exists so that "we used a decoder we trained ourselves" can never be an
    undocumented detail. The choice, the reason, and the held-out numbers travel
    with every result row and into the run manifest.
    """

    decoder: "LoadedDecoder"
    is_retrained: bool
    reason: str
    validation: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.decoder.name

    def note(self) -> str:
        """One line, safe for a CSV cell (no commas)."""
        if not self.is_retrained:
            return f"shipped decoder {self.name}; {self.reason}".replace(",", ";")
        v = self.validation
        return (
            f"retrained decoder {self.name}; held-out Pearson "
            f"{v.get('retrained_mean', float('nan')):+.3f} vs mean-shift "
            f"{v.get('meanshift_mean', float('nan')):+.3f}; won "
            f"{v.get('win_rate', float('nan')) * 100:.0f}% of "
            f"{v.get('n_perturbations', 0)} held-out perturbations"
        ).replace(",", ";")

    def banner(self) -> str:
        head = "RETRAINED" if self.is_retrained else "SHIPPED"
        lines = [
            "-" * 74,
            f"DECODER IN USE: {self.name!r}  [{head}]",
            f"  why: {self.reason}",
        ]
        if self.is_retrained:
            v = self.validation
            lines += [
                f"  held-out Pearson   {v.get('retrained_mean', float('nan')):+.3f}",
                f"  mean-shift Pearson {v.get('meanshift_mean', float('nan')):+.3f}",
                f"  improvement        {v.get('improvement', float('nan')):+.3f}  "
                f"(won {v.get('win_rate', float('nan')) * 100:.0f}% of "
                f"{v.get('n_perturbations', 0)})",
                "  Quote these numbers wherever these results appear.",
            ]
        else:
            lines.append(
                "  This decoder was not fitted to lymph-node tissue. Results are "
                "off-distribution;\n  say so in any write-up."
            )
        lines.append("-" * 74)
        return "\n".join(lines)


def choose_decoder(
    fallback: "LoadedDecoder",
    retrained: "LoadedDecoder | None" = None,
    evaluation=None,
    required_genes: list[str] | None = None,
    min_gene_overlap: float = MIN_GENE_OVERLAP,
) -> DecoderChoice:
    """Use the retrained decoder only if it earned it AND fits the data.

    Three things have to be true, and each failure gives a reason you can quote:

    1. a retrained decoder exists
    2. it cleared both held-out bars (see train_decoder.DecoderEvaluation)
    3. it covers enough of the genes this run needs - otherwise it was fitted on
       a different gene universe and is not a drop-in replacement

    `evaluation` is duck-typed so this module stays independent of the trainer.
    """
    if retrained is None:
        return DecoderChoice(fallback, False, "no retrained decoder was supplied")

    if evaluation is None:
        return DecoderChoice(
            fallback, False,
            "a retrained decoder was supplied but never evaluated on held-out data",
        )

    v = {
        "retrained_mean": float(getattr(evaluation, "retrained_mean", float("nan"))),
        "meanshift_mean": float(getattr(evaluation, "meanshift_mean", float("nan"))),
        "improvement": float(getattr(evaluation, "improvement", float("nan"))),
        "win_rate": float(getattr(evaluation, "win_rate", float("nan"))),
        "n_perturbations": int(getattr(evaluation, "n_perturbations", 0)),
    }

    if not bool(getattr(evaluation, "worth_keeping", False)):
        return DecoderChoice(
            fallback, False,
            f"the retrained decoder did not clear its held-out bars "
            f"(improvement {v['improvement']:+.3f}, won {v['win_rate'] * 100:.0f}%)",
            v,
        )

    needed = [g.upper() for g in (required_genes or [])]
    if needed:
        covered = sum(1 for g in needed if g in retrained.mean_deltas)
        overlap = covered / len(needed)
        if overlap < min_gene_overlap:
            return DecoderChoice(
                fallback, False,
                f"the retrained decoder covers only {overlap:.0%} of the genes this "
                f"run needs (minimum {min_gene_overlap:.0%}) - it was fitted on a "
                "different gene universe, so it is not a drop-in replacement",
                v,
            )

    return DecoderChoice(
        retrained, True,
        f"it beat the trivial predictor by {v['improvement']:+.3f} on "
        f"{v['n_perturbations']} held-out perturbations and covers this gene list",
        v,
    )
