"""Running the model - for real, or pretending, so you can test the pipeline.

Two things worth understanding before you use this:

1. CellGemma's answers are RANDOM. Google's recommended settings sample from a
   distribution (temperature 0.7), so asking the same question twice gives
   different answers. One answer is one coin flip. This module therefore always
   asks several times (`n_samples`) and the analysis works on the spread.

2. The real model needs roughly 18 GB of memory in full precision. A 16 GB
   MacBook Air cannot do this. `MockRunner` lets you build and test every other
   part of the project on your laptop, then swap in `CellGemmaRunner` on a
   machine with a big GPU.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from cglab.prompts import wrap_turns

DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_NEW_TOKENS = 8192


@dataclass
class CellGemmaRunner:
    """The real model. Needs a GPU with ~18 GB (or 4-bit, with caveats)."""

    model_id: str = "google/cellgemma-e4b"
    device_map: str = "auto"
    load_in_4bit: bool = False
    temperature: float = DEFAULT_TEMPERATURE
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    _model: object = field(default=None, repr=False)
    _tokenizer: object = field(default=None, repr=False)

    def load(self) -> "CellGemmaRunner":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs: dict = {"device_map": self.device_map, "dtype": torch.bfloat16}
        if self.load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
            )
            kwargs.pop("dtype")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs).eval()
        return self

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def generate_one(self, prompt: str) -> str:
        import torch

        if not self.is_loaded:
            self.load()
        tok, model = self._tokenizer, self._model
        inputs = tok(wrap_turns(prompt), return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        eot_id = tok.convert_tokens_to_ids("<turn|>")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=self.temperature,
                pad_token_id=tok.pad_token_id,
                eos_token_id=[tok.eos_token_id, eot_id],
            )
        n_in = inputs["input_ids"].shape[1]
        return tok.decode(outputs[0, n_in:], skip_special_tokens=True).strip()

    def generate(self, prompt: str, n_samples: int = 20) -> list[str]:
        """Ask the same question n times. Never rely on a single answer."""
        return [self.generate_one(prompt) for _ in range(n_samples)]


@dataclass
class MockRunner:
    """A stand-in that produces plausibly shaped fake answers.

    Use it to prove the plumbing works - prompt building, parsing, decoding,
    scoring, file output - without a GPU. Its answers are biologically
    meaningless by design, and it labels itself so no result file can be
    mistaken for a real one.
    """

    gene_universe: list[str]
    n_up: int = 60
    n_down: int = 60
    seed: int = 0
    bias_genes: tuple[str, ...] = ()
    bias_strength: float = 0.0

    is_mock: bool = True

    def _rng(self, prompt: str, replicate: int) -> np.random.Generator:
        digest = hashlib.sha256(f"{self.seed}:{replicate}:{prompt}".encode()).digest()
        return np.random.default_rng(int.from_bytes(digest[:8], "little"))

    def generate_one(self, prompt: str, replicate: int = 0) -> str:
        rng = self._rng(prompt, replicate)
        universe = list(self.gene_universe)
        weights = np.ones(len(universe))
        if self.bias_genes and self.bias_strength:
            bias = set(g.upper() for g in self.bias_genes)
            for i, g in enumerate(universe):
                if g.upper() in bias:
                    weights[i] += self.bias_strength
        weights = weights / weights.sum()
        take = min(self.n_up + self.n_down, len(universe))
        chosen = rng.choice(len(universe), size=take, replace=False, p=weights)
        up = [universe[i] for i in chosen[: self.n_up]]
        down = [universe[i] for i in chosen[self.n_up :]]
        return " ".join([f"+{g}" for g in up] + [f"-{g}" for g in down])

    def generate(self, prompt: str, n_samples: int = 20) -> list[str]:
        return [self.generate_one(prompt, replicate=i) for i in range(n_samples)]
