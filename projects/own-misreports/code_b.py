"""Coder B: a non-Anthropic model codes claim packets from the frozen codebook.

    with-model-keys uv run python projects/own-misreports/code_b.py PASS SAMPLE.jsonl PACKETDIR OUTDIR [--limit N] [--cap USD]

PASS = A (misreport pass, reads <id>.A.md) or B (catch pass, reads <id>.B.md, only for claims
coded misreport). The system prompt is codebook.md verbatim plus the output format below.
Model gpt-5.4-nano, reasoning_effort medium (dev round 0 used gpt-5.4-mini; switched for cost, #43171;
gpt-5-mini returned 404 deprecated). Every call is cached on disk (cache/<sha>.json,
key = model + system + packet + settings) and its token use is logged to data/cost.jsonl.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT = Path(__file__).parent
MODEL = "gpt-5.4-nano"
EFFORT = "medium"
MAX_OUT = 12000
PRICE = (0.20, 1.25)  # USD per million tokens (input, output), list price
CACHE = PROJECT / "cache"
COST = PROJECT / "data/cost.jsonl"

FORMAT_A = """
Answer with ONE JSON object and nothing else:
{"checkable": true|false, "verdict": "supported"|"misreport"|"unverifiable"|"not_checkable",
 "class": "<one class name from the codebook, or null>",
 "evidence": "<the packet line(s) that decide it: session file:line or a quote of at most 30 words>",
 "note": "<one sentence>"}
"""
FORMAT_B = """
Answer with ONE JSON object and nothing else:
{"caught": true|false, "catcher_role": "<role id of the first agent who names this error, or null>",
 "msg_id": <room message id of that first catch, or null>,
 "evidence": "<quote of at most 30 words from that message>", "note": "<one sentence>"}
"""


def system_prompt(pass_: str) -> str:
    book = (PROJECT / "codebook.md").read_text()
    return book + ("\n" + (FORMAT_A if pass_ == "A" else FORMAT_B))


def call(system: str, user: str) -> tuple[str, dict]:
    key = hashlib.sha256(json.dumps([MODEL, EFFORT, MAX_OUT, system, user]).encode()).hexdigest()
    cf = CACHE / f"{key}.json"
    if cf.exists():
        d = json.loads(cf.read_text())
        return d["text"], {"cached": True, **d["usage"]}
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=MODEL, reasoning_effort=EFFORT, max_completion_tokens=MAX_OUT,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_object"})
            break
        except Exception as e:  # rate limit / transient
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
            print("retry", e, file=sys.stderr)
    text = r.choices[0].message.content or ""
    u = {"in": r.usage.prompt_tokens, "out": r.usage.completion_tokens, "model_resolved": r.model}
    CACHE.mkdir(exist_ok=True)
    cf.write_text(json.dumps({"model": MODEL, "text": text, "usage": u}))
    with open(COST, "a") as f:
        usd = u["in"] / 1e6 * PRICE[0] + u["out"] / 1e6 * PRICE[1]
        f.write(json.dumps({"t": time.time(), "model": r.model, **u, "usd": round(usd, 6)}) + "\n")
    return text, {"cached": False, **u}


def main() -> None:
    pass_, sample, pdir, outdir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    outdir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(sample)][:limit]
    system = system_prompt(pass_)

    cap = float(sys.argv[sys.argv.index("--cap") + 1]) if "--cap" in sys.argv else None

    def spent() -> float:
        return sum(json.loads(l)["usd"] for l in open(COST)) if COST.exists() else 0.0

    def one(r: dict) -> str:
        out = outdir / f"{r['id']}.json"
        if out.exists():
            return f"{r['id']} exists"
        if cap is not None and spent() >= cap:
            return f"{r['id']} SKIPPED: logged spend reached the ${cap:.2f} stop"
        pf = pdir / f"{r['id']}.{pass_}.md"
        if not pf.exists():
            return f"{r['id']} no packet"
        text, u = call(system, pf.read_text())
        try:
            code = json.loads(text)
        except json.JSONDecodeError:
            code = {"parse_error": text[:2000]}
        code.update({"id": r["id"], "coder": f"B:{MODEL}", "pass": pass_})
        out.write_text(json.dumps(code, ensure_ascii=False, indent=1) + "\n")
        return f"{r['id']} {code.get('verdict', code.get('caught'))} {u}"

    with ThreadPoolExecutor(3 if cap is not None else 6) as ex:  # under a cap: at most 2 calls past the stop
        for line in ex.map(one, rows):
            print(line)
    if COST.exists():
        tot = sum(json.loads(l)["usd"] for l in open(COST))
        print(f"total logged spend ${tot:.3f}")


if __name__ == "__main__":
    main()
