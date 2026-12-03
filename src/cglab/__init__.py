"""cglab - a small lab bench for CellGemma experiments on mediastinal lymphoma.

The project question (in plain words): a composite PMBCL + nodular-sclerosis
classic Hodgkin lymphoma contains two different kinds of cancer cell in one
tumour. Do they react the same way to the same drugs and immune signals?

CellGemma cannot answer that for a patient. It can propose, from gene-activity
data, which reactions are likely to differ - and that is a hypothesis you can
then test in a laboratory.

Everything here is research tooling. Nothing here is medical advice.
"""

__version__ = "0.1.0"

from cglab.decoder import ExpressionDecoder, load_decoder  # noqa: F401
from cglab.prompts import PREAMBLE, build_prompt, top_genes  # noqa: F401
from cglab.runner import CellGemmaRunner, MockRunner  # noqa: F401

__all__ = [
    "ExpressionDecoder",
    "load_decoder",
    "PREAMBLE",
    "build_prompt",
    "top_genes",
    "CellGemmaRunner",
    "MockRunner",
]
