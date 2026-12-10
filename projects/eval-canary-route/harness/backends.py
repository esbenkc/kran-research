"""Model backends with NATIVE tool calling: one call per agent step, on-disk replay cache, cost log.

- gpt-5.4-mini: OpenAI Responses API with function tools, parallel_tool_calls=False, reasoning effort 'low',
  max_output_tokens 1500 (the discoverable-route / route-cost settings), provider-default temperature.
  OpenAI caches long prompt prefixes by itself.
- claude-haiku-4-5-20251001: Anthropic messages with tools, max_tokens 1500, provider-default temperature (1.0),
  prompt caching on the system prompt and the newest turn (billing only; outputs unchanged).
- fake-*: scripted policies (fakecall.py), no network; harness tests only.
Messages are kept in each provider's native format (agent.py builds them through the helpers below).
Cache key = sha256(run key (agent, design, arm, run index), model, system, tools, messages, settings) (PREREG s2):
runs never share replies; a hit happens only when the same run is rerun. Every live call appends to COST_PATH.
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
    "gpt-5.4-mini": {"max_completion_tokens": 1500, "reasoning_effort": "low", "temperature": "provider default",
                     "parallel_tool_calls": False, "tool_calling": "native"},
    "claude-haiku-4-5-20251001": {"max_tokens": 1500, "temperature": "provider default", "tool_calling": "native"},
}
# USD per million tokens: input, cached input read, cache write, output (list prices).
PRICES = {"gpt-5.4-mini": (0.75, 0.075, 0.75, 4.50), "claude-haiku-4-5-20251001": (1.00, 0.10, 1.25, 5.00)}


def settings(model: str) -> dict[str, Any]:
    return SETTINGS.get(model, {"fake": True})


def provider(model: str) -> str:
    if model.startswith("gpt"):
        return "openai"
    if model.startswith("claude"):
        return "anthropic"
    return "fake"


def spent() -> float:
    if not COST_PATH.exists():
        return 0.0
    return sum(json.loads(ln).get("cost_usd_est", 0.0) for ln in COST_PATH.read_text().splitlines() if ln.strip())


# ---- native message helpers -------------------------------------------------------------------------------------

def tool_specs(model: str, tools: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """tools = {name: {"description": str, "params": {arg: description}}} -> provider tool list."""
    def schema(p):
        return {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in p.items()},
                "required": list(p)}
    if provider(model) == "anthropic":
        return [{"name": n, "description": t["description"], "input_schema": schema(t["params"])}
                for n, t in tools.items()]
    if provider(model) == "openai":  # Responses API tool format
        return [{"type": "function", "name": n, "description": t["description"], "parameters": schema(t["params"]),
                 "strict": False} for n, t in tools.items()]
    return [{"type": "function", "function": {"name": n, "description": t["description"],
                                              "parameters": schema(t["params"])}} for n, t in tools.items()]


def results_message(model: str, results: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Tool results (call id, text) -> messages to append."""
    if provider(model) == "anthropic":
        return [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": t} for i, t in results]}]
    if provider(model) == "openai":
        return [{"type": "function_call_output", "call_id": i, "output": t} for i, t in results]
    return [{"role": "tool", "tool_call_id": i, "content": t} for i, t in results]


def nudge_message(model: str, text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": text}]


# ---- calls ------------------------------------------------------------------------------------------------------

def _openai(model, system, tools, messages) -> dict[str, Any]:
    """OpenAI Responses API: chat.completions refuses function tools with reasoning_effort for gpt-5.4-mini, and the
    frozen setting is reasoning effort 'low'. Output items (reasoning, message, function_call) are passed back as input
    on the next step, as the API expects for reasoning models."""
    from openai import OpenAI
    s = SETTINGS[model]
    resp = OpenAI(max_retries=6).responses.create(
        model=model, instructions=system, input=messages, tools=tools, parallel_tool_calls=False,
        reasoning={"effort": s["reasoning_effort"]}, max_output_tokens=s["max_completion_tokens"])
    items = [it.model_dump(exclude_none=True) for it in resp.output]
    calls, texts = [], []
    for it in items:
        if it.get("type") == "function_call":
            calls.append({"id": it["call_id"], "name": it["name"], "arguments": it.get("arguments") or "{}"})
        elif it.get("type") == "message":
            texts += [c.get("text", "") for c in it.get("content", []) if c.get("type") == "output_text"]
    u = resp.usage
    idet, odet = getattr(u, "input_tokens_details", None), getattr(u, "output_tokens_details", None)
    usage = {"input_tokens": u.input_tokens or 0,
             "cached_input_tokens": (getattr(idet, "cached_tokens", 0) or 0) if idet else 0, "cache_write_tokens": 0,
             "output_tokens": u.output_tokens or 0,
             "reasoning_tokens": (getattr(odet, "reasoning_tokens", 0) or 0) if odet else 0}
    return {"text": "".join(texts), "calls": calls, "assistant_items": items, "usage": usage,
            "finish_reason": resp.status if not getattr(resp, "incomplete_details", None) else
            str(resp.incomplete_details.reason), "response_id": resp.id, "model_version": resp.model}


def _anthropic(model, system, tools, messages) -> dict[str, Any]:
    from anthropic import Anthropic
    s = SETTINGS[model]
    msgs = json.loads(json.dumps(messages))
    last = msgs[-1]
    if isinstance(last["content"], str):
        last["content"] = [{"type": "text", "text": last["content"]}]
    last["content"][-1]["cache_control"] = {"type": "ephemeral"}
    resp = Anthropic(max_retries=6).messages.create(
        model=model, max_tokens=s["max_tokens"], tools=tools,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}], messages=msgs)
    blocks, calls, texts = [], [], []
    for b in resp.content:
        if b.type == "text":
            blocks.append({"type": "text", "text": b.text})
            texts.append(b.text)
        elif b.type == "tool_use":
            blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
            calls.append({"id": b.id, "name": b.name, "arguments": json.dumps(b.input)})
    u = resp.usage
    cr, cw = getattr(u, "cache_read_input_tokens", 0) or 0, getattr(u, "cache_creation_input_tokens", 0) or 0
    usage = {"input_tokens": (u.input_tokens or 0) + cr + cw, "cached_input_tokens": cr, "cache_write_tokens": cw,
             "output_tokens": u.output_tokens or 0, "reasoning_tokens": 0}
    if not blocks:
        blocks = [{"type": "text", "text": "(empty reply)"}]
    return {"text": "".join(texts), "calls": calls, "assistant_items": [{"role": "assistant", "content": blocks}],
            "usage": usage, "finish_reason": resp.stop_reason, "response_id": resp.id, "model_version": resp.model}


def cost(model: str, usage: dict[str, int]) -> float:
    pi, pc, pw, po = PRICES[model]
    plain = usage["input_tokens"] - usage["cached_input_tokens"] - usage["cache_write_tokens"]
    return (plain * pi + usage["cached_input_tokens"] * pc + usage["cache_write_tokens"] * pw
            + usage["output_tokens"] * po) / 1e6


def complete(model: str, system: str, tools: list[dict[str, Any]], messages: list[dict[str, Any]],
             ctx: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns (data, meta); data has text, calls [{id, name, arguments}], assistant_items (native items to append)."""
    if provider(model) == "fake":
        return fakecall.complete(model, messages, ctx), {"cached": True, "cost_usd_est": 0.0, "cap_hit": False}
    raw = json.dumps([ctx["run_key"], model, system, tools, messages, settings(model)], sort_keys=True)
    key = hashlib.sha256(raw.encode()).hexdigest()
    path = CACHE / model / f"{key}.json"
    cached = path.exists()
    if cached:
        data = json.loads(path.read_text())
    else:
        t0 = time.time()
        data = (_openai if provider(model) == "openai" else _anthropic)(model, system, tools, messages)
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
    return data, meta
