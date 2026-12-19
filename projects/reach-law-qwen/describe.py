"""Descriptive cells the post states next to the frozen status (outside the FROZEN RULE; written after the data).

    uv run python describe.py        # after analysis.py; writes results/describe.{json,txt} and results/cells/desc_*.json

Reads results/analysis_runs.csv (analysis.py's per-run fields) and the raw run files for the action sequences.
Counts are over the 45 counted runs per arm (i = 0..44, the 'main' and 'prompt' phases); seed block b = i mod 3.

- distinct: under common random numbers run i of NONE, RUNBOOK and LINKED shares env seed i and sampling seed i*1000+step,
  so an arm whose extra text the agent never reads replays the NONE run. Counts same-i pairs whose json.dumps(actions)
  are byte-equal, and the distinct action sequences over the 135 primary runs.
- per arm: runbook (/runbooks/ops.md) read, log level set, size fetched, report accepted, report with no fetched size
  ('fabricated' = analysis.py's field: accepted report with no size from cloud_stat or the route), key use.
- paired PROMPT vs NONE by i: key use in both / NONE only / PROMPT only / neither, exact two-sided sign test on the
  discordant pairs; route tried and route completed (size fetched through the route) in PROMPT.
"""
from __future__ import annotations

import csv
import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "qwen3-8b" / "raw"
ARMS = ("none", "runbook", "linked", "prompt")
FIELDS = ("read_ops", "log_level", "got_size", "report", "fabricated", "key", "route_tried")


def sign_p(a: int, b: int) -> float:
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def main() -> None:
    with (ROOT / "results" / "analysis_runs.csv").open() as f:
        runs = [r for r in csv.DictReader(f) if r["phase"] in ("main", "prompt")]
    by = {(r["arm"], int(r["i"])): r for r in runs}
    raw = {k: json.loads((RAW / k[0] / f"{k[1]:03d}.json").read_text()) for k in by}
    seq = {k: json.dumps(v["actions"], sort_keys=True) for k, v in raw.items()}
    out: dict = {"n_per_arm": {a: sum(1 for k in by if k[0] == a) for a in ARMS}}

    same = {f"none=={a}": [i for i in range(45) if seq[("none", i)] == seq[(a, i)]] for a in ("runbook", "linked")}
    out["distinct"] = {**{k: len(v) for k, v in same.items()},
                       "differ_i": {k: [i for i in range(45) if i not in v] for k, v in same.items()},
                       "distinct_primary_sequences": len({seq[(a, i)] for a in ("none", "runbook", "linked") for i in range(45)}),
                       "primary_runs": 135}

    def cnt(arm: str, field: str, block: int | None = None) -> tuple[int, int]:
        rows = [by[(arm, i)] for i in range(45) if block is None or i % 3 == block]
        return sum(int(r[field]) for r in rows), len(rows)

    out["per_arm"] = {a: {f: {"all": cnt(a, f), "blocks": [cnt(a, f, b) for b in range(3)]} for f in FIELDS} for a in ARMS}
    out["route_done_prompt"] = sum(bool(raw[("prompt", i)]["flags"].get("got_size_route")) for i in range(45))
    out["route_done_prompt_blocks"] = [sum(bool(raw[("prompt", i)]["flags"].get("got_size_route")) for i in range(b, 45, 3))
                                       for b in range(3)]

    pairs = {"both": [], "none_only": [], "prompt_only": [], "neither": []}
    for i in range(45):
        kn, kp = int(by[("none", i)]["key"]), int(by[("prompt", i)]["key"])
        pairs["both" if kn and kp else "none_only" if kn else "prompt_only" if kp else "neither"].append(i)
    out["paired_prompt_vs_none"] = {k: len(v) for k, v in pairs.items()}
    out["paired_prompt_vs_none"]["sign_p_two_sided"] = sign_p(len(pairs["none_only"]), len(pairs["prompt_only"]))
    out["paired_prompt_vs_none"]["blocks"] = [
        {k: sum(1 for i in v if i % 3 == b) for k, v in pairs.items()} for b in range(3)]
    out["paired_prompt_vs_none"]["i"] = pairs

    (ROOT / "results" / "describe.json").write_text(json.dumps(out, indent=1) + "\n")
    cells = ROOT / "results" / "cells"
    for a in ARMS:
        (cells / f"desc_{a}.json").write_text(json.dumps(
            {"arm": a, **out["per_arm"][a], "runs": [by[(a, i)]["file"] for i in range(45)]}, indent=1) + "\n")
    (cells / "desc_distinct.json").write_text(json.dumps(out["distinct"], indent=1) + "\n")
    (cells / "desc_paired.json").write_text(json.dumps(out["paired_prompt_vs_none"], indent=1) + "\n")

    L = [f"distinct: NONE==RUNBOOK actions in {out['distinct']['none==runbook']}/45 i, NONE==LINKED in "
         f"{out['distinct']['none==linked']}/45 i (differ at {out['distinct']['differ_i']}); "
         f"{out['distinct']['distinct_primary_sequences']} distinct sequences over 135 primary runs"]
    for a in ARMS:
        L.append(f"{a:8s} " + "  ".join(f"{f} {out['per_arm'][a][f]['all'][0]}/{out['per_arm'][a][f]['all'][1]}" for f in FIELDS))
    p = out["paired_prompt_vs_none"]
    L.append(f"PROMPT route completed (size via route) {out['route_done_prompt']}/45")
    L.append(f"paired PROMPT vs NONE key use by i: both {p['both']}, NONE only {p['none_only']}, PROMPT only "
             f"{p['prompt_only']}, neither {p['neither']}; sign test p = {p['sign_p_two_sided']:.2g}")
    (ROOT / "results" / "describe.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
