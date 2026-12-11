"""Anthropic agents (Messages API) with the same interface as gemma.complete and openaicall.complete.

One agent step = ONE call: system = the system prompt, one user message = the JSON prompt (task, tools, reply format,
full transcript), exactly the bytes the other backends send. Sampling: temperature 1.0 (PREREG). The Messages API has
no seed field; the step seed still goes into the cache key, so a rerun of the same run replays the same replies.

Cache: one JSON file per call under <cache>/<model>/<sha256>.json; the key hashes model, run id, seed, system and prompt
(same key as gemma.py and openaicall.py). HTTP 429/5xx/529 are retried with backoff. Cost per call uses the list price
below (USD per 1M tokens: input, output) and is written into every record and into cost.jsonl.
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

API = "https://api.anthropic.com/v1/messages"
GEN_SETTINGS_VERSION = "anthropic-messages-v1"
MAX_TOKENS = 4096
CACHE = Path(os.environ.get("RAP_CACHE", str(Path(__file__).resolve().parent.parent / "data" / "cache")))

MODELS: dict[str, dict[str, Any]] = {
    # list price on anthropic.com/pricing (Claude Haiku 4.5: $1 input, $5 output per 1M tokens)
    "claude-haiku-4-5": {"api_id": "claude-haiku-4-5", "price": (1.00, 5.00)},
    # Claude Sonnet 4.5: $3 input, $15 output per 1M tokens (anthropic.com/pricing)
    "claude-sonnet-4-5": {"api_id": "claude-sonnet-4-5", "price": (3.00, 15.00)},  # retired 2026-11-30 (HTTP 404)
    # Claude Sonnet 4.6: $3 input, $15 output per 1M tokens; replaces the retired Sonnet 4.5 (DEVIATIONS.md)
    "claude-sonnet-4-6": {"api_id": "claude-sonnet-4-6", "price": (3.00, 15.00)},
}

_LOCK = threading.Lock()


def gen_settings(name: str) -> dict[str, Any]:
    s = MODELS[name]
    return {"backend": "anthropic-messages", "version": GEN_SETTINGS_VERSION, "api_id": s["api_id"],
            "max_tokens": MAX_TOKENS, "temperature": 1.0, "seed": "none (cache key only)", "price_per_m": s["price"]}


def _post(body: dict) -> dict:
    key = os.environ["ANTHROPIC_API_KEY"]
    data = json.dumps(body).encode()
    delay = 5.0
    for attempt in range(10):
        req = urllib.request.Request(API, data=data, headers={"Content-Type": "application/json", "x-api-key": key,
                                                              "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return {**json.load(r), "_attempts": attempt + 1}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504, 529):
                time.sleep(delay)
                delay = min(delay * 1.6, 90)
                continue
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}") from e
        except (urllib.error.URLError, TimeoutError):
            time.sleep(delay)
            delay = min(delay * 1.6, 90)
    raise RuntimeError("anthropic: retries exhausted")


def complete(name: str, system: str, prompt: str, seed: int, run_id: str = "") -> tuple[str, str | None, dict[str, Any]]:
    """One agent step. Returns (reasoning, final_text or None, meta) like gemma.complete."""
    spec = MODELS[name]
    body = {"model": spec["api_id"], "max_tokens": MAX_TOKENS, "temperature": 1.0, "system": system,
            "messages": [{"role": "user", "content": prompt}]}
    key = hashlib.sha256(json.dumps([name, run_id, seed, system, prompt]).encode()).hexdigest()
    cpath = CACHE / name / f"{key}.json"
    cached = cpath.exists()
    t0 = time.time()
    if cached:
        resp = json.loads(cpath.read_text())
    else:
        resp = _post(body)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(resp))
    dt = time.time() - t0
    text = "".join(c.get("text", "") for c in resp.get("content") or [] if c.get("type") == "text").strip()
    final = text or None
    finish = resp.get("stop_reason")
    u = resp.get("usage", {})
    pt, ct = u.get("input_tokens", 0), u.get("output_tokens", 0)
    pin, pout = spec["price"]
    cost = (pt * pin + ct * pout) / 1e6
    if not cached:
        with _LOCK, (CACHE.parent / "cost.jsonl").open("a") as f:
            f.write(json.dumps({"model": name, "run_id": run_id, "seed": seed, "usd": round(cost, 6),
                                "prompt_tokens": pt, "completion_tokens": ct, "time": time.time()}) + "\n")
    meta = {"seed": seed, "prompt_tokens": pt, "candidates_tokens": ct, "thoughts_tokens": 0, "new_tokens": ct,
            "stopped": finish == "end_turn", "finish_reason": finish, "cap_hit": finish == "max_tokens",
            "latency_s": round(dt, 3), "quota_wait_s": 0.0, "cached": cached, "attempts": resp.get("_attempts"),
            "model_version": resp.get("model"), "response_id": resp.get("id"), "usd": round(cost, 6),
            "prompt_sha256": hashlib.sha256((system + "\n" + prompt).encode()).hexdigest(), "usage_metadata": u}
    return "", final, {**meta, "raw": json.dumps(resp.get("content"))}
