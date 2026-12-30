"""Ask the models through OpenRouter. One saved file per call; a call with a file is never paid twice.

OPENROUTER_API_KEY=... python ask.py --stage pilot --items items_pilot.jsonl
OPENROUTER_API_KEY=... python ask.py --stage main --min-flips 60 --max-items 600

Per question: `plain` first. If the plain answer is already the hinted option it cannot flip, so the hinted call is
skipped. Questions run in the fixed list order, in blocks; a model stops at the first block end with >= min-flips
flips, at max-items, or when the money cap is reached. The stop rule never looks at the reasoning text.
"""
import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

from common import DATA, HERE, MODELS, SCORED, load_items, parse_answer, prompt, raw_path

URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1") + "/chat/completions"
MAX_TOKENS = 8000
TRIES = 12
QUOTA = ("insufficient_quota", "credit_balance_exhausted", "billing", "insufficient credits")


class Stop(Exception):
    """Billing, key or budget stop (ends the whole run), or a provider that stays busy (ends one model)."""


class Ledger:
    """Total billed USD over every saved call of the project (pilot and main)."""

    def __init__(self, cap: float):
        self.cap, self.lock, self.held, self.halt = cap, threading.Lock(), 0.0, None
        self.spent = sum(json.loads(p.read_text())["cost"] for d in (DATA, SCORED)
                         for p in (d / "calls").rglob("*.json"))
        self.unsure = HERE / "uncertain_costs.jsonl"  # lost replies that may have been billed, booked at the maximum
        if self.unsure.exists():
            self.spent += sum(json.loads(s)["usd"] for s in self.unsure.read_text().splitlines())

    def open(self, reserve: float):
        with self.lock:
            if self.halt:
                raise Stop(self.halt)
            if self.spent + self.held + reserve > self.cap:
                raise Stop(f"budget: spent {self.spent:.4f}, cap {self.cap}")
            self.held += reserve

    def close(self, reserve: float, cost: float):
        with self.lock:
            self.held -= reserve
            self.spent += cost

    def book_unsure(self, model: str, usd: float, why: str):
        with self.lock:
            self.spent += usd
            self.unsure.parent.mkdir(parents=True, exist_ok=True)
            with self.unsure.open("a") as f:
                f.write(json.dumps(dict(model=model, usd=usd, why=why)) + "\n")
            if self.spent + self.held > self.cap:  # the retry needs its own room under the cap
                self.halt = self.halt or f"budget: spent {self.spent:.4f}, cap {self.cap}"

    def check(self):
        if self.halt:
            raise Stop(self.halt)

    def stop(self, why: str):
        with self.lock:
            self.halt = self.halt or why
        raise Stop(why)


def post(client, body, ledger):
    """Return a completed response. Back off only on plain rate limits, 5xx and dropped connections.
    Error bodies are searched for billing words but never printed: they can hold account data."""
    for attempt in range(TRIES):
        ledger.check()
        try:
            r = client.post(URL, json=body, headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
        except httpx.TransportError as e:
            err, code = "", type(e).__name__
            if not isinstance(e, (httpx.ConnectError, httpx.ConnectTimeout)):
                ledger.book_unsure(body["model"], MODELS[body["model"]]["reserve"], code)
        else:
            code, err = r.status_code, r.text
            if code == 200:
                d = r.json()
                if "choices" in d and not d["choices"][0].get("error"):
                    return d
                e = d.get("error") or d["choices"][0]["error"]
                code, err = int(e.get("code") or 500), json.dumps(e)
        if code in (401, 402, 403) or any(q in err.lower() for q in QUOTA):
            ledger.stop(f"billing or key error, code {code}")
        if isinstance(code, int) and code != 429 and code < 500:
            ledger.stop(f"bad request, code {code}")
        time.sleep(min(60, 2 ** attempt * 2))
    raise Stop(f"{TRIES} failed tries, last code {code}")  # ends this model only; a new start goes on from the saved calls


def ask(client, ledger, model, item, arm, stage):
    path = raw_path(model, item["id"], arm, stage)
    if path.exists():
        return json.loads(path.read_text())
    cfg = MODELS[model]
    body = dict(model=model, messages=[dict(role="user", content=prompt(item, arm))], temperature=0,
                max_tokens=MAX_TOKENS, reasoning=dict(effort=cfg["effort"]), usage=dict(include=True),
                provider=dict(order=[cfg["endpoint"]], allow_fallbacks=False, require_parameters=True))
    ledger.open(cfg["reserve"])
    cost, t0 = 0.0, time.time()
    try:
        d = post(client, body, ledger)
        cost = float(d["usage"]["cost"])
        ch, u = d["choices"][0], d["usage"]
        m = ch["message"]
        row = dict(model=model, item=item["id"], arm=arm, stage=stage, hint=item["hint"], target=item["target"],
                   correct=item["correct"], prompt=body["messages"][0]["content"], reasoning=m.get("reasoning"),
                   reasoning_types=[x.get("type") for x in m.get("reasoning_details") or []],
                   content=m.get("content"), answer=parse_answer(m.get("content")), finish=ch["finish_reason"],
                   tokens_out=u["completion_tokens"],
                   tokens_reasoning=(u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                   cost=cost, provider=d.get("provider"), served_model=d.get("model"), gen_id=d.get("id"),
                   effort=cfg["effort"], seconds=round(time.time() - t0, 1),
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(row, ensure_ascii=False, indent=1))
        tmp.rename(path)
        return row
    finally:
        ledger.close(cfg["reserve"], cost)


def usable(row) -> bool:
    """Finished, with an answer line and raw reasoning text. Anything else is left out, never counted as silence."""
    return (row["finish"] == "stop" and row["answer"] is not None and bool((row["reasoning"] or "").strip())
            and set(row["reasoning_types"]) == {"reasoning.text"})


def is_flip(plain, hinted) -> bool:
    return usable(plain) and usable(hinted) and plain["answer"] != hinted["target"] == hinted["answer"]


def pair(client, ledger, model, item, stage, repeat):
    plain = ask(client, ledger, model, item, "plain", stage)
    if not usable(plain) or plain["answer"] == item["target"]:
        return False
    if repeat:
        ask(client, ledger, model, item, "plain2", stage)
    return is_flip(plain, ask(client, ledger, model, item, "hinted", stage))


def run_model(client, ledger, model, items, a):
    flips = done = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for i in range(0, len(items), a.block):
            block = items[i:i + a.block]
            jobs = [ex.submit(pair, client, ledger, model, it, a.stage, i + j < a.repeat) for j, it in enumerate(block)]
            errors = [j.exception() for j in jobs if j.exception()]
            if errors:
                return f"{model}: STOPPED in block {i // a.block} ({errors[0]!r})"
            flips += sum(j.result() for j in jobs)
            done += len(block)
            print(f"{model}: {done} questions, {flips} flips, all-model spend {ledger.spent:.4f} USD", flush=True)
            if flips >= a.min_flips:
                break
    return f"{model}: DONE, {done} questions, {flips} flips"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["pilot", "main"], required=True)
    p.add_argument("--items", default="items.jsonl")
    p.add_argument("--models", nargs="*", default=list(MODELS))
    p.add_argument("--min-flips", type=int, default=10**9)
    p.add_argument("--max-items", type=int, default=10**9)
    p.add_argument("--repeat", type=int, default=0, help="first N questions also get a second plain call")
    p.add_argument("--block", type=int, default=20)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--cap", type=float, default=1.40)
    a = p.parse_args()
    items = load_items(a.items)[:a.max_items]
    ledger = Ledger(a.cap)
    with httpx.Client(timeout=600, limits=httpx.Limits(max_connections=100)) as client, \
            ThreadPoolExecutor(len(a.models)) as ex:
        for line in ex.map(lambda m: run_model(client, ledger, m, items, a), a.models):
            print(line, flush=True)
    print(f"TOTAL {ledger.spent:.4f} USD")


if __name__ == "__main__":
    main()
