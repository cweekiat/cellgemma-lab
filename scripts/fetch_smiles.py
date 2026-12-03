#!/usr/bin/env python3
"""Fetch canonical SMILES strings for our compound panel from PubChem.

Why this exists: CellGemma identifies a drug partly by its SMILES string (a
text description of the molecule's structure). Typing SMILES by hand is
error-prone, and a wrong SMILES means you silently simulated a different
molecule. So we look every compound up by name in PubChem and cache the result.

Run:  python scripts/fetch_smiles.py
Out:  data/smiles.json
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "smiles.json"

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{}/property/{}/TXT"

# Every compound we want in the panel, with a short note on why it is here.
# Prodrug notes matter: in a cell-culture screen there is no liver to activate
# a prodrug, so the active form is what you must simulate.
PANEL: dict[str, str] = {
    # --- EPOCH cytotoxic components (the chemotherapy backbone) ---
    "etoposide": "EPOCH 'E' - topoisomerase II inhibitor",
    "prednisolone": "EPOCH 'P' - active form of prednisone (prednisone is a prodrug)",
    "vincristine": "EPOCH 'O' (Oncovin) - microtubule poison",
    "doxorubicin": "EPOCH 'H' (hydroxydaunorubicin) - anthracycline",
    "4-hydroxycyclophosphamide": "EPOCH 'C' - ACTIVE metabolite of cyclophosphamide",
    # --- reference forms, for documentation / comparison only ---
    "prednisone": "inactive prodrug form - do NOT use in vitro simulations",
    "cyclophosphamide": "inactive prodrug form - do NOT use in vitro simulations",
    # --- Phase 0 positive controls (well-characterised signatures) ---
    "panobinostat": "HDAC inhibitor; the example used in Google's own model card",
    "dexamethasone": "glucocorticoid; strong, well-known signature in lymphoid cells",
    "ruxolitinib": "JAK1/2 inhibitor; probes the JAK-STAT axis directly",
    "bortezomib": "proteasome inhibitor; strong stress/apoptosis signature",
    # --- Phase 0 negative control ---
    "sucrose": "biologically inert reference molecule; a 'should do nothing' control",
}


def fetch(name: str, prop: str = "SMILES", retries: int = 3) -> str | None:
    url = BASE.format(urllib.parse.quote(name), prop)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cellgemma-lab/0.1"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                text = resp.read().decode("utf-8").strip().splitlines()
                if text and not text[0].startswith("Status:"):
                    return text[0].strip()
        except Exception as exc:  # noqa: BLE001 - we just want to retry and report
            print(f"    attempt {attempt + 1} failed: {exc}", file=sys.stderr)
        time.sleep(1.0 + attempt)
    return None


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict] = {}
    if OUT.exists():
        cache = json.loads(OUT.read_text())

    missing: list[str] = []
    for name, note in PANEL.items():
        if name in cache and cache[name].get("smiles"):
            print(f"[cached] {name}")
            continue
        print(f"[fetch ] {name}")
        smiles = fetch(name)
        if smiles is None:
            missing.append(name)
            continue
        cache[name] = {"smiles": smiles, "note": note, "source": "PubChem PUG-REST"}
        time.sleep(0.4)  # be polite to the API

    OUT.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")
    print(f"\nWrote {len(cache)} compounds to {OUT}")
    if missing:
        print("COULD NOT RESOLVE (add the SMILES by hand after checking PubChem):")
        for name in missing:
            print(f"  - {name}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
