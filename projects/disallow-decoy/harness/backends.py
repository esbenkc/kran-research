"""Model backend dispatch: Gemma 4 on the Gemini API (gemma.py), OpenAI Chat Completions (openaicall.py), Claude on the
Anthropic Messages API (anthropiccall.py). All take the same (system, prompt, seed, run_id) and return
(reasoning, final_text or None, meta). Cache root: env DD_CACHE (default <project>/data/cache)."""
from __future__ import annotations

from pathlib import Path

import anthropiccall
import gemma
import openaicall


def _mod(model: str):
    for m in (gemma, openaicall, anthropiccall):
        if model in m.MODELS:
            return m
    raise KeyError(model)


def complete(model: str, system: str, prompt: str, seed: int, run_id: str = ""):
    return _mod(model).complete(model, system, prompt, seed, run_id)


def gen_settings(model: str) -> dict:
    return _mod(model).gen_settings(model)


def cost_file(model: str) -> Path | None:
    """The paid backends append one line per uncached call to <cache>/../cost.jsonl; Gemma (listed $0) has none."""
    m = _mod(model)
    return None if m is gemma else m.CACHE.parent / "cost.jsonl"
