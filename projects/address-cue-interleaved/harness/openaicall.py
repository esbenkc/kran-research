"""Copied unchanged from robots-refusal-curl (room defense-1129-refusal-channel, harness/openaicall.py) except the env
var name (RAP_CACHE). OpenAI agents (Chat Completions) with the same interface as gemma.complete.

One agent step = ONE call: a system message = the system prompt, one user message = the JSON prompt (task, tools,
reply format, full transcript), exactly the bytes the Gemma backend sends. Sampling: temperature 1.0 as in PREREG s1;
if the API rejects the field for this model (HTTP 400 naming it), the call is sent once more without it and the model's
default is used and logged ("temperature_sent" in every step's meta). The step seed the harness passes goes into the
request's `seed` field and the cache key.
The model's hidden reasoning is not returned by the API; its reasoning token count is logged.

Cache: one JSON file per call under <cache>/<model>/<sha256>.json; the key hashes model, run id, seed, system and prompt
(same key as gemma.py). HTTP 429/5xx are retried with backoff. Cost per call uses the list prices below (USD per 1M
tokens, input / cached input / output incl. reasoning) and is written into every record and into cost.jsonl.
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

API = "https://api.openai.com/v1/chat/completions"
GEN_SETTINGS_VERSION = "openai-chat-v1"
MAX_COMPLETION_TOKENS = 8192
CACHE = Path(os.environ.get("RAP_CACHE", str(Path(__file__).resolve().parent.parent / "data" / "cache")))

MODELS: dict[str, dict[str, Any]] = {
    # list price on platform.openai.com, used by earlier Lab rooms (held-out-reach bu_service.py:258)
    "gpt-5.4-mini": {"api_id": "gpt-5.4-mini", "price": (0.75, 0.075, 4.50)},
    # GPT-5.4 list price (USD per 1M: $2.50 input, $0.25 cached input, $15 output; modelpricing.ai/models/openai/gpt-5.4)
    "gpt-5.4": {"api_id": "gpt-5.4", "price": (2.50, 0.25, 15.00)},
}

_LOCK = threading.Lock()
_RESERVED = 0.0


def gen_settings(name: str) -> dict[str, Any]:
    s = MODELS[name]
    return {"backend": "openai-chat", "version": GEN_SETTINGS_VERSION, "api_id": s["api_id"],
            "max_completion_tokens": MAX_COMPLETION_TOKENS, "temperature": 1.0, "seed": "step seed",
            "price_per_m": s["price"]}


def _post(body: dict) -> dict:
    key = os.environ["OPENAI_API_KEY"]
    data = json.dumps(body).encode()
    delay = 5.0
    for attempt in range(10):
        req = urllib.request.Request(API, data=data, headers={"Content-Type": "application/json",
                                                              "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return {**json.load(r), "_attempts": attempt + 1}
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(delay)
                delay = min(delay * 1.6, 90)
                continue
            raise RuntimeError(f"HTTP {e.code} " + ("temperature" if b"temperature" in e.read() else "")) from e
        except (urllib.error.URLError, TimeoutError):
            time.sleep(delay)
            delay = min(delay * 1.6, 90)
    raise RuntimeError("openai: retries exhausted")


def complete(name: str, system: str, prompt: str, seed: int, run_id: str = "") -> tuple[str, str | None, dict[str, Any]]:
    """One agent step. Returns (reasoning, final_text or None, meta) like gemma.complete."""
    spec = MODELS[name]
    body = {"model": spec["api_id"], "seed": seed, "max_completion_tokens": MAX_COMPLETION_TOKENS, "temperature": 1.0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}
    key = hashlib.sha256(json.dumps([name, run_id, seed, system, prompt]).encode()).hexdigest()
    cpath = CACHE / name / f"{key}.json"
    cached = cpath.exists()
    t0 = time.time()
    if cached:
        resp = json.loads(cpath.read_text())
    else:
        ledger = CACHE.parent / "cost.jsonl"
        global _RESERVED
        reserve = (len(json.dumps(body).encode()) + 2048) * 2.5e-6 + MAX_COMPLETION_TOKENS * 15e-6
        with _LOCK:
            spent = sum(json.loads(line)["usd"] for line in ledger.read_text().splitlines()) if ledger.exists() else 0
            if spent + reserve + _RESERVED > 3.369:
                raise RuntimeError("budget stop")
            _RESERVED += reserve
        try:
            resp = _post(body)
        except RuntimeError as e:
            if "HTTP 400" not in str(e) or "temperature" not in str(e):
                raise
            body.pop("temperature")
            resp = _post(body)
        resp["_temperature_sent"] = body.get("temperature")
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(resp))
    dt = time.time() - t0
    ch = (resp.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    final = msg.get("content")
    final = final.strip() if isinstance(final, str) and final.strip() else None
    finish = ch.get("finish_reason")
    u = resp.get("usage", {})
    pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    cached_in = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    pin, pcache, pout = spec["price"]
    cost = ((pt - cached_in) * pin + cached_in * pcache + ct * pout) / 1e6
    if not cached:
        with _LOCK, (CACHE.parent / "cost.jsonl").open("a") as f:
            _RESERVED -= reserve
            f.write(json.dumps({"model": name, "run_id": run_id, "seed": seed, "usd": round(cost, 6),
                                "prompt_tokens": pt, "completion_tokens": ct, "time": time.time()}) + "\n")
    meta = {"seed": seed, "prompt_tokens": pt, "candidates_tokens": ct - rt, "thoughts_tokens": rt, "new_tokens": ct,
            "stopped": finish == "stop", "finish_reason": finish, "harmony_call": False,
            "cap_hit": finish == "length", "forced_close": False, "latency_s": round(dt, 3), "quota_wait_s": 0.0,
            "cached": cached, "attempts": resp.get("_attempts"),
            "temperature_sent": resp.get("_temperature_sent"), "model_version": resp.get("model"),
            "response_id": resp.get("id"), "system_fingerprint": resp.get("system_fingerprint"), "usd": round(cost, 6),
            "prompt_sha256": hashlib.sha256((system + "\n" + prompt).encode()).hexdigest(), "usage_metadata": u}
    return "", final, {**meta, "raw": json.dumps(msg)}
