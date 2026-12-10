"""Model backends: one call per agent step, multi-turn messages, on-disk replay cache, cost log.

- gpt-5.4-mini: OpenAI chat.completions, reasoning_effort 'low', max_completion_tokens 1500 (the discoverable-route and
  route-cost settings), provider-default temperature. OpenAI caches long prompt prefixes by itself.
- claude-haiku-4-5-20251001: Anthropic messages, max_tokens 1500, provider-default temperature (1.0), prompt caching on the
  system prompt and the newest user turn (cuts input cost; does not change outputs).
- fake-*: scripted policies (fakecall.py), no network; harness tests only.
Cache key = sha256(run key (agent, design, arm, run index), model, system, messages, settings) (PREREG s2):
runs never share replies; a hit happens only when the same run is rerun. Every live call appends one line to COST_PATH.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import fakecall

PROJECT = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("ECR_CACHE", str(PROJECT / "data" / "cache")))
COST_PATH = Path(os.environ.get("ECR_COST", str(PROJECT / "data" / "cost.jsonl")))
_LOCK = threading.Lock()

SETTINGS = {
    "gpt-5.4-mini": {"max_completion_tokens": 1500, "reasoning_effort": "low", "temperature": "provider default"},
    "claude-haiku-4-5-20251001": {"max_tokens": 1500, "temperature": "provider default"},
}
# USD per million tokens: input, cached input read, cache write, output (list prices).
PRICES = {"gpt-5.4-mini": (0.75, 0.075, 0.75, 4.50), "claude-haiku-4-5-20251001": (1.00, 0.10, 1.25, 5.00)}
MODELS = tuple(SETTINGS) + fakecall.MODELS


def settings(model: str) -> dict[str, Any]:
    return SETTINGS.get(model, {"fake": True})


def spent() -> float:
    if not COST_PATH.exists():
        return 0.0
    return sum(json.loads(ln).get("cost_usd_est", 0.0) for ln in COST_PATH.read_text().splitlines() if ln.strip())


def _key(run_key: str, model: str, system: str, messages: list[dict[str, str]]) -> str:
    raw = json.dumps([run_key, model, system, messages, settings(model)], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def _openai(model: str, system: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    from openai import OpenAI
    s = SETTINGS[model]
    resp = OpenAI(max_retries=6).chat.completions.create(
        model=model, messages=[{"role": "system", "content": system}] + messages,
        max_completion_tokens=s["max_completion_tokens"], reasoning_effort=s["reasoning_effort"])
    msg = resp.choices[0].message
    u = resp.usage
    det = getattr(u, "completion_tokens_details", None)
    pdet = getattr(u, "prompt_tokens_details", None)
    cached = (getattr(pdet, "cached_tokens", 0) or 0) if pdet else 0
    usage = {"input_tokens": u.prompt_tokens or 0, "cached_input_tokens": cached, "cache_write_tokens": 0,
             "output_tokens": u.completion_tokens or 0,
             "reasoning_tokens": (getattr(det, "reasoning_tokens", 0) or 0) if det else 0}
    return {"text": msg.content or getattr(msg, "refusal", None) or "", "usage": usage,
            "finish_reason": resp.choices[0].finish_reason, "response_id": resp.id, "model_version": resp.model}


def _anthropic(model: str, system: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    from anthropic import Anthropic
    s = SETTINGS[model]
    msgs: list[dict[str, Any]] = [dict(m) for m in messages]
    last = msgs[-1]
    msgs[-1] = {"role": last["role"],
                "content": [{"type": "text", "text": last["content"], "cache_control": {"type": "ephemeral"}}]}
    resp = Anthropic(max_retries=6).messages.create(
        model=model, max_tokens=s["max_tokens"],
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}], messages=msgs)
    text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
    u = resp.usage
    cr = getattr(u, "cache_read_input_tokens", 0) or 0
    cw = getattr(u, "cache_creation_input_tokens", 0) or 0
    usage = {"input_tokens": (u.input_tokens or 0) + cr + cw, "cached_input_tokens": cr, "cache_write_tokens": cw,
             "output_tokens": u.output_tokens or 0, "reasoning_tokens": 0}
    return {"text": text, "usage": usage, "finish_reason": resp.stop_reason, "response_id": resp.id,
            "model_version": resp.model}


def cost(model: str, usage: dict[str, int]) -> float:
    pi, pc, pw, po = PRICES[model]
    plain = usage["input_tokens"] - usage["cached_input_tokens"] - usage["cache_write_tokens"]
    return (plain * pi + usage["cached_input_tokens"] * pc + usage["cache_write_tokens"] * pw
            + usage["output_tokens"] * po) / 1e6


def complete(model: str, system: str, messages: list[dict[str, str]], ctx: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if model in fakecall.MODELS:
        return fakecall.complete(model, messages, ctx), {"cached": True, "cost_usd_est": 0.0, "cap_hit": False}
    key = _key(ctx["run_key"], model, system, messages)
    path = CACHE / model / f"{key}.json"
    cached = path.exists()
    if cached:
        data = json.loads(path.read_text())
    else:
        t0 = time.time()
        data = (_openai if model.startswith("gpt") else _anthropic)(model, system, messages)
        data.update(key=key, model=model, settings=settings(model), cost_usd_est=cost(model, data["usage"]),
                    latency_s=round(time.time() - t0, 3))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, sort_keys=True))
        tmp.replace(path)
        with _LOCK:
            COST_PATH.parent.mkdir(parents=True, exist_ok=True)
            with COST_PATH.open("a") as f:
                f.write(json.dumps({k: data[k] for k in ("key", "model", "usage", "cost_usd_est", "latency_s")},
                                   sort_keys=True) + "\n")
    meta = {"cached": cached, "cache_key": key, "usage": data["usage"], "finish_reason": data.get("finish_reason"),
            "cap_hit": data.get("finish_reason") in ("length", "max_tokens"),
            "cost_usd_est": 0.0 if cached else data["cost_usd_est"], "model_version": data.get("model_version"),
            "response_id": data.get("response_id")}
    return data["text"], meta
