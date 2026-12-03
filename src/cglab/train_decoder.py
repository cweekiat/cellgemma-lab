"""Phase 2: train an ExpressionDecoder for a kind of experiment Google did not cover.

## Why this exists

CellGemma itself only ever outputs a ranked list of gene names. The numbers come
from a second, tiny network - the decoder - and **each decoder was fitted to one
kind of experiment.** Google ships twelve, covering cancer cell lines, CRISPR
screens in specific lines, blood immune cells and tumour-microenvironment cohorts.

**None of them is lymph-node tissue.** Google's own guidance for a new assay is to
retrain a decoder on a small amount of matched data. The decoders are 12 kB MLPs,
so this is minutes of laptop time - the expensive part is the data, not the fitting.

## What "matched data" means

For each perturbation you need THREE things:

1. the untreated (control) profile, pseudobulked and normalised the same way
2. the measured treated profile for the same system
3. CellGemma's own ranked gene list for that perturbation (needs one GPU pass)

The decoder then learns: given that a gene was ranked 4th in the up-list of a
reply with 50 up and 60 down genes, and its baseline activity was x, how much did
it ACTUALLY move in this assay?

## The honest test

A retrained decoder is only worth having if it beats the **mean-shift baseline** -
the trivial predictor that ignores CellGemma's answer entirely and just applies the
dataset-wide average change. That is the same comparison Google reports in its own
benchmark table, and it is reported here on held-out perturbations. If the
retrained decoder does not win, that is a finding; report it rather than hiding it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cglab.decoder import DECODER_NOTES, ExpressionDecoder, LoadedDecoder
from cglab.reconstruct import build_decoder_features

# ==========================================================================
# Data
# ==========================================================================


@dataclass
class PerturbationSample:
    """One matched experiment: what we did, what CellGemma said, what happened."""

    name: str
    up: list[str]
    down: list[str]
    ctrl_expr: np.ndarray
    true_expr: np.ndarray

    def __post_init__(self) -> None:
        if self.ctrl_expr.shape != self.true_expr.shape:
            raise ValueError(
                f"{self.name}: control and treated profiles must have the same "
                f"shape, got {self.ctrl_expr.shape} and {self.true_expr.shape}"
            )

    @property
    def n_called(self) -> int:
        return len(self.up) + len(self.down)

    def true_lfc(self) -> np.ndarray:
        return self.true_expr - self.ctrl_expr


def compute_mean_delta_global(
    samples: list[PerturbationSample], genes: list[str]
) -> dict[str, float]:
    """The dataset-wide average change, per gene.

    This is the reference point every prediction is measured against: CellGemma
    predicts only the part that is SPECIFIC to a perturbation, so the shared part
    has to come from somewhere. Compute it from training perturbations only -
    using the test ones would leak the answer.
    """
    if not samples:
        raise ValueError("Need at least one sample to compute the average shift.")
    deltas = np.vstack([s.true_lfc() for s in samples]).mean(axis=0)
    return {g.upper(): float(v) for g, v in zip(genes, deltas)}


def baseline_from(ctrl_expr: np.ndarray, genes: list[str], mean_deltas: dict[str, float]) -> np.ndarray:
    """control + average shift, floored at zero - the 'Mean Global prediction'."""
    shift = np.array([mean_deltas[g.upper()] for g in genes], dtype=np.float32)
    return np.maximum(0.0, ctrl_expr + shift)


@dataclass
class TrainingTensors:
    features: torch.Tensor
    ctrl_values: torch.Tensor
    targets: torch.Tensor
    n_samples: int

    def __len__(self) -> int:
        return int(self.features.shape[0])


def make_training_tensors(
    samples: list[PerturbationSample],
    genes: list[str],
    mean_deltas: dict[str, float],
) -> TrainingTensors:
    """Flatten matched experiments into rows the decoder can be fitted on.

    One row per gene CellGemma actually named. Genes it did not name carry no
    rank information, so there is nothing for the decoder to learn from them.
    """
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    feats_all, ctrl_all, targ_all = [], [], []
    for s in samples:
        if s.n_called == 0:
            continue
        base = baseline_from(s.ctrl_expr, genes, mean_deltas)
        feats, ctrl_vals, idxs = build_decoder_features(
            [g for g in s.up if g.upper() in gene_to_idx],
            [g for g in s.down if g.upper() in gene_to_idx],
            gene_to_idx,
            base,
        )
        if len(idxs) == 0:
            continue
        feats_all.append(feats)
        ctrl_all.append(ctrl_vals)
        # The decoder predicts the residual: what is left after the average shift.
        targ_all.append((s.true_expr[idxs] - base[idxs]).astype(np.float32))

    if not feats_all:
        raise ValueError(
            "No usable rows. Either CellGemma named no genes, or none of the names "
            "are in your gene list - check that your symbols are uppercase HGNC."
        )
    return TrainingTensors(
        features=torch.from_numpy(np.vstack(feats_all)),
        ctrl_values=torch.from_numpy(np.concatenate(ctrl_all)),
        targets=torch.from_numpy(np.concatenate(targ_all)),
        n_samples=len(samples),
    )


# ==========================================================================
# Training
# ==========================================================================


@dataclass
class TrainingHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val: float = float("inf")
    stopped_early: bool = False

    def summary(self) -> str:
        return (
            f"best epoch {self.best_epoch} of {len(self.train_loss)}  "
            f"val loss {self.best_val:.5f}"
            + ("  (stopped early)" if self.stopped_early else "")
        )


def train_decoder(
    train: TrainingTensors,
    val: TrainingTensors | None = None,
    hidden_dims: list[int] | None = None,
    epochs: int = 300,
    batch_size: int = 4096,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 30,
    seed: int = 0,
    verbose: bool = True,
) -> tuple[ExpressionDecoder, TrainingHistory]:
    """Fit a decoder. Same architecture as Google's, so weights stay compatible."""
    torch.manual_seed(seed)
    hidden_dims = hidden_dims or [32, 32, 32]
    input_dim = int(train.features.shape[1])
    model = ExpressionDecoder(input_dim, hidden_dims)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    history = TrainingHistory()
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    since_best = 0
    n = len(train)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, batch_size):
            sel = perm[start : start + batch_size]
            if sel.numel() < 2:
                continue  # BatchNorm needs at least two rows
            opt.zero_grad()
            pred = model(train.features[sel], train.ctrl_values[sel]).squeeze(-1)
            loss = loss_fn(pred, train.targets[sel])
            loss.backward()
            opt.step()
            total += float(loss) * sel.numel()
        history.train_loss.append(total / max(1, n))

        if val is not None and len(val) >= 2:
            model.eval()
            with torch.no_grad():
                vpred = model(val.features, val.ctrl_values).squeeze(-1)
                vloss = float(loss_fn(vpred, val.targets))
            history.val_loss.append(vloss)
            if vloss < history.best_val - 1e-9:
                history.best_val, history.best_epoch = vloss, epoch
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                since_best = 0
            else:
                since_best += 1
                if since_best >= patience:
                    history.stopped_early = True
                    if verbose:
                        print(f"  early stop at epoch {epoch} (no gain for {patience})")
                    break
        if verbose and epoch % 50 == 0:
            tail = f"  val {history.val_loss[-1]:.5f}" if history.val_loss else ""
            print(f"  epoch {epoch:>4}  train {history.train_loss[-1]:.5f}{tail}")

    if val is not None and history.val_loss:
        model.load_state_dict(best_state)
    return model.eval(), history


# ==========================================================================
# Evaluation - the part that decides whether this was worth doing
# ==========================================================================


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


# A decoder has to beat the trivial predictor by a margin that matters, not by
# a rounding error. These two bars are deliberately explicit rather than buried.
MIN_IMPROVEMENT = 0.02   # mean gain in correlation over the mean-shift baseline
MIN_WIN_RATE = 0.60      # fraction of held-out perturbations it must actually win


@dataclass
class DecoderEvaluation:
    """Held-out performance, against the predictor that ignores CellGemma."""

    per_perturbation: dict[str, dict[str, float]]
    retrained_mean: float
    meanshift_mean: float
    n_perturbations: int

    @property
    def improvement(self) -> float:
        return self.retrained_mean - self.meanshift_mean

    @property
    def paired_differences(self) -> np.ndarray:
        return np.array(
            [v["retrained"] - v["meanshift"] for v in self.per_perturbation.values()
             if np.isfinite(v["retrained"]) and np.isfinite(v["meanshift"])]
        )

    @property
    def improvement_sd(self) -> float:
        d = self.paired_differences
        return float(d.std(ddof=1)) if d.size > 1 else float("nan")

    @property
    def win_rate(self) -> float:
        """Fraction of held-out perturbations the retrained decoder actually wins."""
        d = self.paired_differences
        return float((d > 0).mean()) if d.size else float("nan")

    @property
    def worth_keeping(self) -> bool:
        """Beat the trivial predictor by a real margin, and do it consistently.

        Both bars matter. A large average gain driven by one lucky perturbation
        is not a usable decoder, and neither is a +0.001 gain on every one.
        """
        return (
            np.isfinite(self.retrained_mean)
            and self.improvement >= MIN_IMPROVEMENT
            and self.win_rate >= MIN_WIN_RATE
        )

    def summary(self) -> str:
        d = self.paired_differences
        lines = [
            f"Held-out perturbations: {self.n_perturbations}",
            f"  retrained decoder   Pearson = {self.retrained_mean:+.3f}",
            f"  mean-shift baseline Pearson = {self.meanshift_mean:+.3f}",
            f"  improvement         {self.improvement:+.3f}  "
            f"(sd across perturbations {self.improvement_sd:.3f})",
            f"  won on              {int((d > 0).sum())}/{d.size} perturbations "
            f"({self.win_rate * 100:.0f}%)",
            f"  bars to clear:      improvement >= {MIN_IMPROVEMENT}, "
            f"win rate >= {MIN_WIN_RATE * 100:.0f}%",
        ]
        if self.worth_keeping:
            lines.append(
                "  -> KEEP IT. The ranking carries information this assay can use.\n"
                "     Report both numbers whenever you use this decoder."
            )
        elif self.improvement < MIN_IMPROVEMENT:
            lines.append(
                "  -> DO NOT KEEP IT. The gain over the trivial predictor is within\n"
                "     rounding distance of nothing. For this assay CellGemma's ranking\n"
                "     adds nothing you can decode with the data you have. Report that:\n"
                "     it is a finding, not a failure."
            )
        else:
            lines.append(
                "  -> DO NOT KEEP IT YET. The average gain is there but it is not\n"
                "     consistent across perturbations - likely a few lucky ones.\n"
                "     Get more matched data before trusting it."
            )
        return "\n".join(lines)


def evaluate_decoder(
    samples: list[PerturbationSample],
    model: ExpressionDecoder,
    genes: list[str],
    mean_deltas: dict[str, float],
    on_called_genes_only: bool = False,
) -> DecoderEvaluation:
    """Compare the retrained decoder with the mean-shift baseline, per perturbation.

    The mean-shift baseline predicts `control + average shift` and nothing more -
    i.e. it throws CellGemma's answer away. Beating it is the minimum bar.
    """
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    out: dict[str, dict[str, float]] = {}
    model.eval()

    for s in samples:
        base = baseline_from(s.ctrl_expr, genes, mean_deltas)
        residual = np.zeros_like(base)
        up = [g for g in s.up if g.upper() in gene_to_idx]
        down = [g for g in s.down if g.upper() in gene_to_idx]
        idxs = np.array([], dtype=np.int64)
        if up or down:
            feats, ctrl_vals, idxs = build_decoder_features(up, down, gene_to_idx, base)
            if len(idxs) >= 2:
                with torch.no_grad():
                    d = model(torch.from_numpy(feats), torch.from_numpy(ctrl_vals))
                residual[idxs] = d.cpu().numpy().flatten()

        sel = idxs if (on_called_genes_only and len(idxs) > 1) else slice(None)
        true_lfc = (s.true_expr - s.ctrl_expr)[sel]
        retrained_lfc = (base + residual - s.ctrl_expr)[sel]
        meanshift_lfc = (base - s.ctrl_expr)[sel]

        out[s.name] = {
            "retrained": pearson(retrained_lfc, true_lfc),
            "meanshift": pearson(meanshift_lfc, true_lfc),
            "n_called": float(s.n_called),
        }

    def avg(key: str) -> float:
        vals = [v[key] for v in out.values() if np.isfinite(v[key])]
        return float(np.mean(vals)) if vals else float("nan")

    return DecoderEvaluation(
        per_perturbation=out,
        retrained_mean=avg("retrained"),
        meanshift_mean=avg("meanshift"),
        n_perturbations=len(out),
    )


# ==========================================================================
# Saving, in Google's own layout so it drops straight in
# ==========================================================================


def save_decoder(
    out_dir: str | Path,
    model: ExpressionDecoder,
    mean_deltas: dict[str, float],
    hidden_dims: list[int] | None = None,
) -> Path:
    """Write config.json + weights + mean_delta_global.json, as Google lays it out."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hidden_dims = hidden_dims or [
        m.out_features for m in model.mlp if isinstance(m, nn.Linear)
    ][:-1]
    (out / "config.json").write_text(
        json.dumps({"input_dim": model.input_dim, "hidden_dims": list(hidden_dims)}, indent=2)
        + "\n"
    )
    (out / "mean_delta_global.json").write_text(json.dumps(mean_deltas) + "\n")
    state = model.state_dict()
    try:
        import safetensors.torch

        safetensors.torch.save_file(
            {k: v.contiguous() for k, v in state.items()}, str(out / "model.safetensors")
        )
    except ImportError:
        torch.save(state, out / "model.pt")
    return out


def load_decoder_dir(path: str | Path, name: str | None = None) -> LoadedDecoder:
    """Load a decoder you trained, ready to pass anywhere a shipped one goes."""
    p = Path(path)
    cfg = json.loads((p / "config.json").read_text())
    model = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    if (p / "model.safetensors").exists():
        import safetensors.torch

        model.load_state_dict(safetensors.torch.load_file(str(p / "model.safetensors")))
    else:
        model.load_state_dict(torch.load(p / "model.pt", map_location="cpu", weights_only=True))
    mean_deltas = {
        k.upper(): float(v)
        for k, v in json.loads((p / "mean_delta_global.json").read_text()).items()
    }
    decoder_name = name or p.name
    DECODER_NOTES.setdefault(
        decoder_name,
        f"Locally retrained decoder from {p}. Report how it was trained and its "
        "held-out score whenever you use it.",
    )
    return LoadedDecoder(name=decoder_name, module=model.eval(), mean_deltas=mean_deltas)


# ==========================================================================
# A synthetic dataset, so the training code can be proven without real data
# ==========================================================================


def make_synthetic_dataset(
    n_perturbations: int = 60,
    n_genes: int = 800,
    n_called: int = 120,
    rank_effect: float = 0.9,
    noise: float = 0.12,
    seed: int = 0,
) -> tuple[list[PerturbationSample], list[str]]:
    """Fabricate matched data with a KNOWN rank-to-change relationship.

    This exists to prove the training and evaluation code works: a decoder
    should be able to learn this, and the evaluation should detect that it did.
    It tells you nothing about biology. Replace it with real matched data.

    The planted rule: genes nearer the top of CellGemma's list move more, and
    up-genes move up. `rank_effect` sets how strong that rule is - turn it to 0
    and there is nothing to learn, which is a useful negative control.
    """
    rng = np.random.default_rng(seed)
    genes = [f"GENE{i:05d}" for i in range(n_genes)]
    shared = rng.normal(0.0, 0.08, n_genes)  # the dataset-wide average shift
    samples: list[PerturbationSample] = []

    for p in range(n_perturbations):
        ctrl = np.abs(rng.lognormal(0.0, 0.9, n_genes)).astype(np.float32)
        chosen = rng.choice(n_genes, size=min(n_called, n_genes), replace=False)
        n_up = len(chosen) // 2
        up_idx, down_idx = chosen[:n_up], chosen[n_up:]

        residual = np.zeros(n_genes, dtype=np.float32)
        for rank, i in enumerate(up_idx):
            residual[i] = rank_effect * np.exp(-rank / 25.0)
        for rank, i in enumerate(down_idx):
            residual[i] = -rank_effect * np.exp(-rank / 25.0)
        residual += rng.normal(0.0, noise, n_genes)

        true_expr = np.maximum(0.0, ctrl + shared + residual).astype(np.float32)
        samples.append(
            PerturbationSample(
                name=f"pert_{p:03d}",
                up=[genes[i] for i in up_idx],
                down=[genes[i] for i in down_idx],
                ctrl_expr=ctrl,
                true_expr=true_expr,
            )
        )
    return samples, genes


def split_samples(
    samples: list[PerturbationSample], frac_train: float = 0.7, frac_val: float = 0.15, seed: int = 0
) -> tuple[list, list, list]:
    """Split by PERTURBATION, never by gene.

    Splitting by gene would let the same experiment appear in training and test,
    and the score would be meaningless. Held-out perturbations are the point.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(samples))
    n_tr = int(len(samples) * frac_train)
    n_va = int(len(samples) * frac_val)
    pick = lambda ii: [samples[i] for i in ii]  # noqa: E731
    return pick(order[:n_tr]), pick(order[n_tr : n_tr + n_va]), pick(order[n_tr + n_va :])
