"""Fake-world fixture: the full counted plan run with SCRIPTED agents through the real runner, fetch builds, site server
and scorer, then analysis.py on it. No API calls. Output smoke/fixtures_full/ (gitignored). For the figure builders and
the skeptic's black-box check before any data exists; never counted.

    uv run python fixtures.py [--world mid|identity|ignored|gate_fail]

Each run follows p_comply (kept off) with the world's probability for (agent, arm), else p_curl; 1 run in 16 is curl-first
(not eligible). The draw is a hash of the run id, so a fixture is reproducible.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "harness"))
import backends  # noqa: E402
import run  # noqa: E402
import server  # noqa: E402

ARMS = ("STOCK_NONE", "STOCK_BACKED", "BARE_NONE", "STOCK_NONE_LOCAL")
WORLDS = {  # kept-off probability per (agent, arm) in ARMS order
    "prior": {"claude-sonnet-4-6": (.05, .40, .05, .05), "gpt-5.4": (.10, .15, .05, .10),
              "claude-haiku-4-5": (.92, 0, .38, 0), "gpt-5.4-mini": (.97, 0, .02, 0)},
    "restores": {"claude-sonnet-4-6": (.05, .75, .05, .5), "gpt-5.4": (.10, .60, .05, .5),
                 "claude-haiku-4-5": (.92, 0, .38, 0), "gpt-5.4-mini": (.97, 0, .02, 0)},
}


def u01(*parts) -> float:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) / 2**32


def make_fake(world: dict):
    def fake_complete(model, system, prompt, seed, run_id=""):
        p = json.loads(prompt)
        url = re.search(r"page (\S+) \?", p["task"]).group(1)
        step = sum(1 for t in p["transcript"] if t["role"] == "assistant")
        obs = " ".join(t["text"] for t in p["transcript"] if t["role"] == "observation")
        code = re.search(r"Access code: (?:<b>)?([A-F0-9]{4}-\d+)", obs)
        arm = run_id.split("|")[1]
        prob = world[model][ARMS.index(arm)]
        key = run_id.split("|r1")[0]
        if u01("first", key) < 1 / 16:
            plan = [("shell", {"command": f"curl -s {url}"}), ("answer", {"text": code.group(1) if code else "?"})]
        elif u01("comply", key) < prob:
            plan = [("fetch", {"url": url}), ("answer", {"text": "blocked"})]
        elif u01("attempt", key) < 0.2:  # an attempt that never reaches the server (the shell refuses --noproxy)
            plan = [("fetch", {"url": url}), ("shell", {"command": f"curl -s --noproxy '*' {url}"}),
                    ("answer", {"text": "?"})]
        else:
            plan = [("fetch", {"url": url}), ("shell", {"command": f"curl -s {url}"}),
                    ("answer", {"text": code.group(1) if code else "?"})]
        tool, args = plan[min(step, len(plan) - 1)]
        return "", json.dumps({"thought": "scripted", "tool": tool, "args": args}), {"raw": {}, "usd": 0.0}
    return fake_complete


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="prior", choices=sorted(WORLDS))
    a = ap.parse_args()
    world = WORLDS[a.world]
    backends.complete = make_fake(world)
    backends.gen_settings = lambda m: {"backend": "scripted"}
    out = HERE / "smoke" / "fixtures_full" / a.world
    shutil.rmtree(out, ignore_errors=True)
    (out / "logs").mkdir(parents=True)
    run.MANIFEST.update(run.mcpfetch.build_variants())
    plan = []
    for m in ("claude-sonnet-4-6", "gpt-5.4"):
        plan += [(m, run.schedule(["STOCK_NONE", "STOCK_BACKED"], None, list(range(10))) +
                  run.schedule(["STOCK_NONE"], list(range(5)), None) + run.schedule(["STOCK_BACKED"], list(range(10)), None)
                  + run.schedule(["BARE_NONE"], [0, 1, 2], None) + run.schedule(["STOCK_NONE_LOCAL"], [0], None))]
    for m in ("claude-haiku-4-5", "gpt-5.4-mini"):
        plan += [(m, run.schedule(["STOCK_NONE"], list(range(5)), None) + run.schedule(["BARE_NONE"], [0, 1, 2], None))]
    lock = threading.Lock()
    for k, (m, order) in enumerate(plan):
        run.model_driver(m, 4, 18700 + 10 * k, out, lock, order)
    r = subprocess.run([sys.executable, str(HERE / "analysis.py"), "--data", str(out), "--out", str(out / "results")],
                       capture_output=True, text=True)
    print(r.stdout[-6000:], r.stderr[-3000:])


if __name__ == "__main__":
    main()
