"""Building the exact text CellGemma expects.

CellGemma is not a chatbot. It was trained on one fixed text layout, and
Google's documentation says changing that layout degrades the predictions. So
this module exists to make the layout impossible to get wrong by hand.

The layout, in order:
    1. a fixed preamble, word for word
    2. a description of what you are doing to the cells
    3. "Source:"   - the 1000 busiest genes in the untreated cells
    4. "Mean Global prediction:" - the average expected result, as a reference
    5. "Target: "  - left blank; the model fills this in
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Must be used word for word. Do not reword, reflow or "tidy" this.
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# The Gemma 4 conversation wrapper. Tokenize with add_special_tokens=False so
# <bos> is not added a second time.
TURN_TEMPLATE = "<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"

TOP_K = 1000


def top_genes(values: np.ndarray, genes: list[str], k: int = TOP_K) -> str:
    """The k busiest genes, most active first, space separated.

    Genes with zero activity are dropped: a gene that is switched off carries
    no information about this cell.
    """
    order = np.argsort(values)[::-1]
    ranked = [genes[i] for i in order if values[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(
    perturbation_text: str,
    genes: list[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    k: int = TOP_K,
) -> str:
    """Assemble the full prompt in the one layout CellGemma was trained on."""
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes, k)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes, k)}\n"
        "Target: "
    )


def wrap_turns(prompt: str) -> str:
    return TURN_TEMPLATE.format(prompt=prompt)


# --------------------------------------------------------------------------
# Describing what you are doing to the cells.
# Each perturbation type has its own required wording.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Drug:
    """A small molecule: needs a name, a structure and a dose."""

    name: str
    smiles: str
    concentration_um: float

    def text(self) -> str:
        return (
            f"Drug name: {self.name}\n"
            f"Drug SMILES: {self.smiles}\n"
            f"Concentration: {self.concentration_um:g} uM"
        )


@dataclass(frozen=True)
class Knockdown:
    """Switching one gene down. Needs the gene's sentence, not its symbol."""

    gene: str
    sentence: str

    def text(self) -> str:
        return f"Gene knockdown: {self.sentence}"


@dataclass(frozen=True)
class Cytokine:
    """An immune signal, e.g. interferon-gamma (IFNG). Also uses the sentence."""

    gene: str
    sentence: str

    def text(self) -> str:
        return f"{self.gene} {self.sentence}"


@dataclass(frozen=True)
class ClinicalTreatment:
    """A named clinical therapy, written as plain text. Weakest-evidence route."""

    name: str

    def text(self) -> str:
        return self.name


@dataclass(frozen=True)
class Combination:
    """Two or more perturbations at once: each written out in full, in order."""

    parts: tuple

    def text(self) -> str:
        return "\n".join(part.text() for part in self.parts)


def perturbation_text(perturbation) -> str:
    """Accept any perturbation object (or a raw string) and return its text."""
    if isinstance(perturbation, str):
        return perturbation
    return perturbation.text()
