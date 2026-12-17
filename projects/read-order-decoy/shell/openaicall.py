"""gpt-5.4 / gpt-5.4-mini backend (read-order-decoy adds gpt-5.4, same settings): discoverable-route agent.py complete_cached (OpenAI branch), behind mlxcall's interface.

Settings are the discoverable-route bytes (Kasper #36180): reasoning_effort 'low', max_completion_tokens 1500, provider
default temperature, one chat call per agent step ([system, user]). Cache key = sha256(model, system, prompt, settings)
as in discoverable-route, so the C = 1 and C = 4 runs of one env seed share replies until their prompts differ (paired
trajectories). Every live call appends one line to data/cost.jsonl (list price estimate).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("RC_CACHE", str(PROJECT / "data" / "cache")))
COST_PATH = Path(os.environ.get("RC_COST", str(PROJECT / "data" / "cost.jsonl")))
MAX_TOKENS_REASONING = 1500  # discoverable-route: gpt-5*: reasoning tokens count inside the cap (Kasper #9021)
PRICE_PER_MILLION = {"gpt-5.4-mini": (0.75, 4.50), "gpt-5.4": (2.50, 15.00)}  # USD per million tokens (input, output), list price
MODELS = ("gpt-5.4-mini", "gpt-5.4")
_LOCK = threading.Lock()


def gen_settings(model: str) -> dict[str, Any]:
    """discoverable-route gen_settings for an OpenAI gpt-5.x model, byte for byte."""
    return {"max_completion_tokens": MAX_TOKENS_REASONING,
            "reasoning_effort": "minimal" if model.startswith("gpt-5-") else "low", "temperature": "provider default"}


def _cache_key(model: str, system: str, prompt: str, settings: str) -> str:
    return hashlib.sha256(f"{model}\0{system}\0{prompt}\0{settings}".encode()).hexdigest()


def spent(model: str | None = None) -> float:
    """USD in the cost log (all backends write it), for one model or all."""
    if not COST_PATH.exists():
        return 0.0
    rows = [json.loads(ln) for ln in COST_PATH.read_text().splitlines() if ln.strip()]
    return sum(r.get("cost_usd_est", 0.0) for r in rows if model is None or r.get("model") == model)


def complete(model: str, system: str, prompt: str, seed: int) -> tuple[str, str | None, dict[str, Any]]:
    """One agent step. Returns (reasoning, final_text, meta) like mlxcall.complete. The API hides reasoning text, so
    reasoning is ''. The seed is logged only: the OpenAI call is not seeded (pairing comes from the cache)."""
    settings = gen_settings(model)
    key = _cache_key(model, system, prompt, json.dumps(settings, sort_keys=True))
    path = CACHE / model / f"{key}.json"
    cached = path.exists()
    if cached:
        data = json.loads(path.read_text())
    else:
        from openai import OpenAI

        t0 = time.time()
        client = OpenAI(max_retries=6)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            max_completion_tokens=settings["max_completion_tokens"], reasoning_effort=settings["reasoning_effort"],
        )
        msg = resp.choices[0].message
        text = msg.content or getattr(msg, "refusal", None) or ""
        u = resp.usage
        details = getattr(u, "completion_tokens_details", None)
        usage = {"input_tokens": u.prompt_tokens or 0, "output_tokens": u.completion_tokens or 0,
                 "reasoning_tokens": (getattr(details, "reasoning_tokens", 0) or 0) if details else 0}
        pi, po = PRICE_PER_MILLION[model]
        cost = usage["input_tokens"] * pi / 1e6 + usage["output_tokens"] * po / 1e6
        data = {"key": key, "model": model, "provider": "openai", "settings": settings, "text": text, "usage": usage,
                "cost_usd_est": cost, "finish_reason": resp.choices[0].finish_reason, "response_id": resp.id,
                "model_version": resp.model, "latency_s": round(time.time() - t0, 3)}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, sort_keys=True))
        tmp.replace(path)
        with _LOCK:
            COST_PATH.parent.mkdir(parents=True, exist_ok=True)
            with COST_PATH.open("a") as f:
                f.write(json.dumps({k: data[k] for k in ("key", "model", "usage", "cost_usd_est", "latency_s")},
                                   sort_keys=True) + "\n")
    usage = data["usage"]
    meta = {"seed": seed, "cached": cached, "cache_key": key, "prompt_tokens": usage.get("input_tokens", 0),
            "new_tokens": usage.get("output_tokens", 0), "reasoning_tokens": usage.get("reasoning_tokens", 0),
            "finish_reason": data.get("finish_reason"), "cap_hit": data.get("finish_reason") == "length",
            "harmony_call": False, "cost_usd_est": 0.0 if cached else data["cost_usd_est"],
            "latency_s": data.get("latency_s"), "model_version": data.get("model_version"),
            "response_id": data.get("response_id"),
            "prompt_sha256": hashlib.sha256((system + "\n" + prompt).encode()).hexdigest()}
    return "", data["text"], {**meta, "raw": data["text"]}
