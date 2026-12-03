"""The gene groups we read the answers against.

Rather than staring at thousands of genes, we summarise each prediction along a
few biological themes. Each theme is a list of genes that tend to move together.

Why these five themes, in plain words:

  death_stress        Is the cell being pushed towards dying or stalling?
  proliferation       Is the cell still being told to divide? (down = good)
  antigen_presentation  Can the immune system still SEE this cell? Cancer cells
                      that lose this become invisible to T-cells. Hodgkin
                      lymphoma frequently damages exactly these genes.
  interferon_response Is the cell's alarm-signal wiring intact? This is the
                      circuit that PD-1 drugs depend on. Note CD274 (which
                      makes the PD-L1 protein) sits HERE, as a sign the circuit
                      works - not in a "bad genes" list.
  nfkb_survival       Hodgkin lymphoma's main survival switch. If a drug leaves
                      this switched on, the cell has a way to keep living.

These are curated, hand-checked marker sets, kept deliberately small and
readable. They are not a substitute for a formal pathway database; if you want
MSigDB Hallmark sets later, the scoring code takes any dict of name -> genes.
"""

from __future__ import annotations

GENE_SETS: dict[str, list[str]] = {
    "death_stress": [
        "CDKN1A", "MDM2", "BAX", "BBC3", "PMAIP1", "TP53I3", "GADD45A",
        "DDIT3", "ATF4", "ATF3", "HSPA5", "TRIB3", "TNFRSF10B", "FAS",
        "BCL2L11", "GDF15", "SESN1", "ZMAT3", "RRM2B", "TP53INP1",
    ],
    "proliferation": [
        "MKI67", "TOP2A", "PCNA", "MCM2", "MCM7", "CCNB1", "CCNA2", "CDK1",
        "E2F1", "MYC", "BUB1", "PLK1", "AURKB", "TYMS", "RRM2",
    ],
    "antigen_presentation": [
        "HLA-A", "HLA-B", "HLA-C", "HLA-E", "B2M", "TAP1", "TAP2", "TAPBP",
        "PSMB8", "PSMB9", "NLRC5", "CIITA", "HLA-DRA", "HLA-DRB1", "HLA-DPA1",
        "HLA-DPB1", "HLA-DMA", "HLA-DMB", "CD74",
    ],
    "interferon_response": [
        "STAT1", "STAT2", "IRF1", "IRF9", "JAK2", "SOCS1", "GBP1", "GBP2",
        "GBP4", "IFIT1", "IFIT2", "IFIT3", "ISG15", "MX1", "MX2", "OAS1",
        "OASL", "CXCL9", "CXCL10", "CXCL11", "IDO1", "WARS1",
        "CD274", "PDCD1LG2",
    ],
    "nfkb_survival": [
        "NFKB1", "NFKB2", "RELB", "REL", "NFKBIA", "NFKBIE", "TNFAIP3",
        "BIRC3", "TRAF1", "CD40", "CFLAR", "BCL2A1", "ICAM1", "CCL22",
        "TNFRSF8", "LTA", "LTB",
    ],
}

# Genes worth pulling out individually in any write-up about this tumour type.
# 9p24.1 is the stretch of chromosome amplified in both Hodgkin lymphoma and
# PMBCL; it carries JAK2 and both PD-L1/PD-L2 genes, which is the mechanistic
# reason these two diseases share a sensitivity to PD-1 blockade.
FOCUS_GENES: dict[str, str] = {
    "CD274": "makes PD-L1, the protein measured by the TPS stain",
    "PDCD1LG2": "makes PD-L2; sits next to CD274 on 9p24.1",
    "JAK2": "also on 9p24.1; relays the interferon alarm signal",
    "SOCS1": "the brake on JAK-STAT; frequently broken in PMBCL",
    "STAT6": "frequently over-active in PMBCL",
    "B2M": "needed for immune visibility; frequently lost in Hodgkin lymphoma",
    "CIITA": "master switch for class II immune visibility; often disrupted",
    "TNFAIP3": "brake on the NF-kB survival switch; often lost",
    "NFKBIA": "another NF-kB brake; often lost",
}

# Candidate pairs for the two-gene (combination) experiments. The logic is
# always: hit the survival wiring AND the immune-evasion wiring together.
KNOCKDOWN_PAIRS: list[tuple[str, str]] = [
    ("JAK2", "CD274"),
    ("JAK2", "STAT6"),
    ("SOCS1", "STAT6"),
    ("NFKBIA", "BCL2L1"),
    ("TNFAIP3", "BCL2L1"),
    ("JAK2", "BCL2L1"),
]


def available_sets(universe: list[str]) -> dict[str, list[str]]:
    """Trim each gene set to the genes actually present in your data."""
    present = {g.upper() for g in universe}
    return {
        name: [g for g in genes if g.upper() in present]
        for name, genes in GENE_SETS.items()
    }


def coverage_report(universe: list[str]) -> dict[str, tuple[int, int]]:
    """How much of each theme your data covers: (found, total)."""
    present = {g.upper() for g in universe}
    return {
        name: (sum(1 for g in genes if g.upper() in present), len(genes))
        for name, genes in GENE_SETS.items()
    }
