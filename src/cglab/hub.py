"""Loading files out of the CellGemma repository on Hugging Face.

The repository holds the model weights plus three kinds of helper file:
  - decoders/<name>/   : the small "translator" networks (see decoder.py)
  - controls_sample.json : example untreated cells to use as a starting point
  - kg_sentences.json  : one plain-English sentence describing each gene

Downloads are cached by huggingface_hub, so you pay the download cost once.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path

MODEL_ID = os.environ.get("CELLGEMMA_MODEL_ID", "google/cellgemma-e4b")


def _hf_download(filename: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(MODEL_ID, filename))


@functools.lru_cache(maxsize=32)
def load_hf_json(filename: str) -> dict:
    """Download (once) and parse a JSON file from the CellGemma repo."""
    return json.loads(_hf_download(filename).read_text())


@functools.lru_cache(maxsize=1)
def kg_sentences() -> dict[str, str]:
    """Gene name -> the knowledge-graph sentence CellGemma expects.

    CellGemma was trained to read genes described in words, not as bare
    symbols. Asking for "MYC" is not the same as giving it MYC's sentence.
    This file is ~31 MB, so the first call is slow.
    """
    return load_hf_json("kg_sentences.json")


def kg_sentence(gene: str) -> str:
    """Return the sentence for one gene, raising a clear error if absent."""
    table = kg_sentences()
    key = gene.upper()
    if key not in table:
        raise KeyError(
            f"{key!r} has no knowledge-graph sentence in kg_sentences.json. "
            "CellGemma was not trained on a bare symbol, so this gene cannot "
            "be used as a knockdown or cytokine perturbation."
        )
    return table[key].strip()


@functools.lru_cache(maxsize=1)
def controls() -> dict:
    """Example untreated ('control') cells shipped with the model (~65 MB)."""
    return load_hf_json("controls_sample.json")


def control_datasets() -> list[str]:
    return sorted(controls().keys())
