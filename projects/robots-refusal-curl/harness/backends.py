"""Model backend dispatch: Gemma 4 on the Gemini API (gemma.py), OpenAI Chat Completions (openaicall.py), or the
optional local Qwen3-1.7B on MLX (mlxcall.py, reported only).
Both take the same (system, prompt, seed, run_id) and return (reasoning, final_text or None, meta)."""
from __future__ import annotations

import gemma
import openaicall


def _mod(model: str):
    if model in gemma.MODELS:
        return gemma
    if model in openaicall.MODELS:
        return openaicall
    if model == "qwen3-1.7b":  # optional local agent; mlx is imported only when it is used
        import mlxcall
        return mlxcall
    raise KeyError(model)


def complete(model: str, system: str, prompt: str, seed: int, run_id: str = ""):
    return _mod(model).complete(model, system, prompt, seed, run_id)


def gen_settings(model: str) -> dict:
    return _mod(model).gen_settings(model)
