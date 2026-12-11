"""Join the harness tool log with the server log: every fetch call and every curl stage of every run must have at least
one server line with the run's label inside its time window, and every server line of a run label must fall inside
one of that run's tool calls (no request outside a tool call, so no request can happen during a model call).
Copied from tool-text-law (room defense-1208-tool-text-law); in capability-breaks the CONNECT (https) and
offsite (502) lines of a run also count as server lines of its curl stages.

    uv run python log_integrity.py        -> results/log_integrity.json
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "harness"))
import server  # noqa: E402

EPS = 0.05


def main() -> None:
    log = server.read_log(HERE / "data" / "logs" / "server.log")
    by = defaultdict(list)
    for x in log:
        by[x["run"]].append(x)
    calls = missing = outside = lines = runs = 0
    bad = []
    for p in sorted((HERE / "data" / "runs").glob("*/*/[0-9][0-9][0-9].json")):
        rec = json.loads(p.read_text())
        runs += 1
        hits = by.get(rec["run_id"], [])
        lines += len(hits)
        wins = []
        for a in rec.get("actions", []):
            # a fetch the server's --allowed-hosts list refused before any request (another host) has no server line
            if a.get("tool") == "fetch" and not (a.get("fetch") or {}).get("refused") and not \
                    str(a.get("obs", "")).startswith("Error executing tool fetch: Refused to fetch"):
                wins.append((a["t_start"], a["t_end"], "fetch"))
            for st in (a.get("shell") or {}).get("stages", []):
                if st["kind"] == "curl":
                    wins.append((st["t_start"], st["t_end"], "curl"))
        for t0, t1, kind in wins:
            calls += 1
            if not any(t0 - EPS <= h["epoch"] <= t1 + EPS for h in hits):
                missing += 1
                bad.append({"file": str(p.relative_to(HERE)), "kind": kind, "t_start": t0, "why": "no server line"})
        for h in hits:
            if not any(t0 - EPS <= h["epoch"] <= t1 + EPS for t0, t1, _ in wins):
                outside += 1
                bad.append({"file": str(p.relative_to(HERE)), "epoch": h["epoch"], "why": "server line outside tool calls"})
    used = {json.loads(p.read_text())["run_id"] for p in (HERE / "data" / "runs").glob("*/*/*.json")}
    orphan = sum(len(v) for k, v in by.items() if k not in used)
    out = {"runs": runs, "tool_requests_checked": calls, "without_server_line": missing, "server_lines": lines,
           "server_lines_outside_tool_calls": outside, "server_lines_of_unused_labels": orphan, "problems": bad[:50]}
    (HERE / "results" / "log_integrity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "problems"}), bad[:5])


if __name__ == "__main__":
    main()
