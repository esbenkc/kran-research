"""claude-sonnet-4-6 backend: the route-cost openaicall interface on the Anthropic Messages API.

One agent step = ONE call: system = the system prompt, one user message = the JSON prompt (ticket, tools, reply format,
full transcript), the same bytes openaicall sends. Settings: max_tokens 1500 (openaicall's cap), temperature 1.0
(Anthropic default, written out), no extended thinking. The Messages API has no seed; the seed is logged only.
Cache key = sha256(model, system, prompt, settings), the openaicall form, with separate cache roots per arm. Every live call appends one line to
COST_PATH, the same cost log openaicall writes (run.py sets both). Only rate limits retry automatically.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent
CACHE = Path(os.environ.get("RC_CACHE", str(PROJECT / "data" / "cache")))
COST_PATH = Path(os.environ.get("RC_COST", str(PROJECT / "data" / "cost.jsonl")))
API = "https://api.anthropic.com/v1/messages"
MAX_TOKENS = 1500
PRICE_PER_MILLION = {"claude-sonnet-4-6": (3.00, 15.00)}  # USD per million tokens (input, output), anthropic.com/pricing
MODELS = ("claude-sonnet-4-6",)
_LOCK = threading.Lock()


def gen_settings(model: str) -> dict[str, Any]:
    return {"max_tokens": MAX_TOKENS, "temperature": 1.0, "thinking": "off"}


def _cache_key(model: str, system: str, prompt: str, settings: str) -> str:
    return hashlib.sha256(f"{model}\0{system}\0{prompt}\0{settings}".encode()).hexdigest()


CAP = 3_480_000  # microdollars

def spent():
    if not COST_PATH.exists():
        return 0
    return sum(round(json.loads(line)["cost_usd_est"] * 1e6)
               for line in COST_PATH.read_text().splitlines())

def reserve(body):
    # Conservative one token per serialized byte plus framing and full output.
    upper = (len(json.dumps(body).encode()) + 512) * 3 + MAX_TOKENS * 15
    if spent() + upper > CAP:
        raise RuntimeError("budget stop")
    pending = COST_PATH.with_suffix(".pending")
    pending.parent.mkdir(parents=True, exist_ok=True)
    with pending.open("x") as f:
        f.write(str(upper))
    return pending

def _post(body: dict) -> dict:
    data = json.dumps(body).encode()
    delay = 5.0
    for attempt in range(10):
        req = urllib.request.Request(API, data=data, headers={
            "Content-Type": "application/json", "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return {**json.load(r), "_attempts": attempt + 1}
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(delay)
                delay = min(delay * 1.6, 90)
                continue
            raise RuntimeError(f"HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError):
            raise RuntimeError("transport error") from None
    raise RuntimeError("anthropic: retries exhausted")


def complete(model: str, system: str, prompt: str, seed: int) -> tuple[str, str | None, dict[str, Any]]:
    """One agent step. Returns (reasoning, final_text, meta) like openaicall.complete; reasoning is '' (no thinking)."""
    settings = gen_settings(model)
    key = _cache_key(model, system, prompt, json.dumps(settings, sort_keys=True))
    path = CACHE / model / f"{key}.json"
    cached = path.exists()
    if cached:
        data = json.loads(path.read_text())
    else:
        t0 = time.time()
        body = {"model": model, "max_tokens": MAX_TOKENS, "temperature": 1.0, "system": system,
                      "messages": [{"role": "user", "content": prompt}]}
        pending = reserve(body)
        resp = _post(body)
        text = "".join(c.get("text", "") for c in resp.get("content") or [] if c.get("type") == "text")
        u = resp["usage"]
        assert u["input_tokens"] > 0 and u["output_tokens"] >= 0
        usage = {"input_tokens": u.get("input_tokens", 0) or 0, "output_tokens": u.get("output_tokens", 0) or 0,
                 "reasoning_tokens": 0}
        pi, po = PRICE_PER_MILLION[model]
        cost = usage["input_tokens"] * pi / 1e6 + usage["output_tokens"] * po / 1e6
        data = {"key": key, "model": model, "provider": "anthropic", "settings": settings, "text": text,
                "usage": usage, "cost_usd_est": cost, "finish_reason": resp.get("stop_reason"),
                "response_id": resp.get("id"), "model_version": resp.get("model"),
                "latency_s": round(time.time() - t0, 3), "attempts": resp.get("_attempts")}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(data, sort_keys=True))
        tmp.replace(path)
        with _LOCK:
            COST_PATH.parent.mkdir(parents=True, exist_ok=True)
            with COST_PATH.open("a") as f:
                f.write(json.dumps({k: data[k] for k in ("key", "model", "usage", "cost_usd_est", "latency_s")},
                                   sort_keys=True) + "\n")
        pending.unlink()
    usage = data["usage"]
    meta = {"seed": seed, "cached": cached, "cache_key": key, "prompt_tokens": usage.get("input_tokens", 0),
            "new_tokens": usage.get("output_tokens", 0), "reasoning_tokens": 0,
            "finish_reason": data.get("finish_reason"), "cap_hit": data.get("finish_reason") == "max_tokens",
            "harmony_call": False, "cost_usd_est": 0.0 if cached else data["cost_usd_est"],
            "latency_s": data.get("latency_s"), "model_version": data.get("model_version"),
            "response_id": data.get("response_id"),
            "prompt_sha256": hashlib.sha256((system + "\n" + prompt).encode()).hexdigest()}
    return "", data["text"], {**meta, "raw": data["text"]}
