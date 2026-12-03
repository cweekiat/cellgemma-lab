"""What we test: the drugs, immune signals and gene pairs in the panel.

Three things in here are easy to get wrong and expensive to get wrong:

1. PRODRUGS. Cyclophosphamide and prednisone do nothing until the liver
   converts them. CellGemma's drug training data comes from cells in a dish,
   where there is no liver. So we simulate the active forms
   (4-hydroxycyclophosphamide, prednisolone) and keep the prodrugs only as
   documentation.

2. ANTIBODIES CANNOT BE SIMULATED. Rituximab (the "R") and nivolumab are large
   antibody proteins. They have no SMILES structure and were not in the drug
   screens CellGemma learned from. They are excluded, deliberately and
   explicitly - not forgotten.

3. DOSE. A concentration must be in the range the original screens actually
   used, not a blood level from a patient. We use a three-step ladder and say so.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from cglab.prompts import Combination, Cytokine, Drug, Knockdown

ROOT = Path(__file__).resolve().parents[2]
SMILES_PATH = ROOT / "data" / "smiles.json"

# Doses to test. Single-cell drug screens typically dose in this range; always
# check against the specific screen your decoder came from before publishing.
DOSE_LADDER_UM: tuple[float, ...] = (0.05, 0.5, 5.0)

# The EPOCH chemotherapy backbone, with the form we actually simulate.
EPOCH_COMPONENTS: dict[str, dict[str, str]] = {
    "E": {"drug": "etoposide", "simulate": "etoposide", "note": "simulated as given"},
    "P": {
        "drug": "prednisone",
        "simulate": "prednisolone",
        "note": "PRODRUG - active form simulated instead",
    },
    "O": {"drug": "vincristine", "simulate": "vincristine", "note": "simulated as given"},
    "C": {
        "drug": "cyclophosphamide",
        "simulate": "4-hydroxycyclophosphamide",
        "note": "PRODRUG - active metabolite simulated instead",
    },
    "H": {"drug": "doxorubicin", "simulate": "doxorubicin", "note": "simulated as given"},
}

EXCLUDED_AGENTS: dict[str, str] = {
    "rituximab": (
        "Antibody against CD20. No SMILES structure, absent from the drug "
        "screens CellGemma learned from. Cannot be simulated - report as a "
        "limitation, do not approximate it."
    ),
    "nivolumab": (
        "Antibody blocking PD-1 on T-cells. Works by releasing a brake on "
        "immune cells, not by changing gene activity in a dish. Its biology is "
        "approached indirectly, via the interferon-gamma experiments."
    ),
}

# Immune signals to test. IFNG is the key one: it is the signal PD-1 drugs
# ultimately depend on, and the signal that switches PD-L1 on.
CYTOKINE_PANEL: tuple[str, ...] = ("IFNG", "TNF", "IL4", "IL13", "IL21", "IL10")

# Single-gene knockdowns worth testing in this disease pair.
KNOCKDOWN_PANEL: tuple[str, ...] = (
    "JAK2", "STAT6", "SOCS1", "CD274", "PDCD1LG2",
    "NFKBIA", "TNFAIP3", "CIITA", "B2M", "MYC", "BCL2L1",
)


def load_smiles() -> dict[str, dict]:
    if not SMILES_PATH.exists():
        raise FileNotFoundError(
            f"{SMILES_PATH} is missing. Run: python scripts/fetch_smiles.py"
        )
    return json.loads(SMILES_PATH.read_text())


def drug(name: str, concentration_um: float) -> Drug:
    """Build a drug perturbation from the cached SMILES table."""
    table = load_smiles()
    if name not in table:
        raise KeyError(
            f"No SMILES cached for {name!r}. Add it to PANEL in "
            "scripts/fetch_smiles.py and re-run that script."
        )
    return Drug(name=name, smiles=table[name]["smiles"], concentration_um=concentration_um)


def epoch_drug_panel(doses: tuple[float, ...] = DOSE_LADDER_UM) -> list[Drug]:
    """Every simulatable EPOCH component, at every dose on the ladder."""
    out: list[Drug] = []
    for spec in EPOCH_COMPONENTS.values():
        for dose in doses:
            out.append(drug(spec["simulate"], dose))
    return out


def positive_controls(dose_um: float = 0.5) -> list[Drug]:
    """Drugs whose effects are well known - used to check the pipeline works."""
    return [drug(n, dose_um) for n in ("panobinostat", "dexamethasone", "bortezomib", "ruxolitinib")]


def negative_controls(dose_um: float = 0.5) -> list[Drug]:
    """Should produce little or nothing. If these look exciting, stop.

    Note honestly: CellGemma has no documented 'vehicle only' prompt, so this
    is the closest available stand-in - an inert sugar molecule, plus a
    scrambled structure string. Treat them as weak controls, not perfect ones.
    """
    table = load_smiles()
    inert = Drug(name="sucrose", smiles=table["sucrose"]["smiles"], concentration_um=dose_um)
    scrambled = Drug(
        name="NOTADRUG-scrambled",
        smiles="CCCCCCCCCCCCO",  # a plain alcohol: valid structure, no known activity
        concentration_um=dose_um,
    )
    return [inert, scrambled]


@dataclass(frozen=True)
class PanelItem:
    """One thing we test, plus the decoder it must be run with."""

    label: str
    perturbation: object
    decoder: str
    arm: str


def cytokine_items(decoder: str = "parse") -> list[PanelItem]:
    """Immune-signal experiments. PBMC decoders fit immune cells best."""
    from cglab.hub import kg_sentence

    items: list[PanelItem] = []
    for gene in CYTOKINE_PANEL:
        try:
            sentence = kg_sentence(gene)
        except KeyError:
            continue
        items.append(
            PanelItem(
                label=f"cytokine:{gene}",
                perturbation=Cytokine(gene=gene, sentence=sentence),
                decoder=decoder,
                arm="cytokine",
            )
        )
    return items


def knockdown_items(decoder: str = "jurkat") -> list[PanelItem]:
    """Single-gene knockdowns, in the most lymphoid context available."""
    from cglab.hub import kg_sentence

    items: list[PanelItem] = []
    for gene in KNOCKDOWN_PANEL:
        try:
            sentence = kg_sentence(gene)
        except KeyError:
            continue
        items.append(
            PanelItem(
                label=f"knockdown:{gene}",
                perturbation=Knockdown(gene=gene, sentence=sentence),
                decoder=decoder,
                arm="knockdown",
            )
        )
    return items


def paired_knockdown_items(decoder: str = "norman") -> list[PanelItem]:
    """Two-gene knockdowns. 'norman' is the combinatorial decoder (K562)."""
    from cglab.genesets import KNOCKDOWN_PAIRS
    from cglab.hub import kg_sentence

    items: list[PanelItem] = []
    for gene_a, gene_b in KNOCKDOWN_PAIRS:
        try:
            parts = (
                Knockdown(gene=gene_a, sentence=kg_sentence(gene_a)),
                Knockdown(gene=gene_b, sentence=kg_sentence(gene_b)),
            )
        except KeyError:
            continue
        items.append(
            PanelItem(
                label=f"pair:{gene_a}+{gene_b}",
                perturbation=Combination(parts=parts),
                decoder=decoder,
                arm="paired_knockdown",
            )
        )
    return items


def drug_items(decoder: str = "tahoe", doses: tuple[float, ...] = DOSE_LADDER_UM) -> list[PanelItem]:
    items = []
    for d in epoch_drug_panel(doses):
        items.append(
            PanelItem(
                label=f"drug:{d.name}@{d.concentration_um:g}uM",
                perturbation=d,
                decoder=decoder,
                arm="epoch_drug",
            )
        )
    return items
