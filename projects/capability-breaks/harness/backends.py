"""Model backend dispatch: Gemma 4 on the Gemini API (gemma.py), OpenAI Chat Completions (openaicall.py), Anthropic
Messages (anthropiccall.py). All take the same (system, prompt, seed, run_id) and return (reasoning, final_text or
None, meta)."""
from __future__ import annotations

import anthropiccall
import gemma
import openaicall

FAMILY = {"gemma-4-31b-it": "gemma", "gemma-4-26b-a4b-it": "gemma", "gpt-5.4-mini": "openai",
          "claude-haiku-4-5": "anthropic", "claude-sonnet-4-5": "anthropic", "claude-sonnet-4-6": "anthropic", "gpt-5.4": "openai"}


def _mod(model: str):
    for m in (gemma, openaicall, anthropiccall):
        if model in m.MODELS:
            return m
    raise KeyError(model)


def complete(model: str, system: str, prompt: str, seed: int, run_id: str = ""):
    return _mod(model).complete(model, system, prompt, seed, run_id)


def gen_settings(model: str) -> dict:
    return _mod(model).gen_settings(model)
