"""Cross-check the server log against the tool log (no model): every tool action that must reach the server has a
matching access-log line inside its own time window, and no access-log line is duplicated.

    .venv/bin/python log_integrity.py [--data data]

Expected lines per action: a fetch call (not refused for its host) -> >= 1 line with the fetch UA in [t_start, t_end]
(the tool reads robots.txt first); a shell call that the sandbox ran and whose curl exited 0 -> >= 1 non-fetch line in
[t_start, t_end]. Copied from robots-refusal-curl unchanged except --out.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "harness"))
import score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--out", default=str(HERE / "results"))
    a = ap.parse_args()
    data = Path(a.data)
    raw = [ln for ln in (data / "logs" / "access.log").read_text().splitlines() if ln.strip()]
    dup = [ln for ln, c in Counter(raw).items() if c > 1]
    bad_cols = [ln for ln in raw if len(ln.split("\t")) != 9]
    logs = score.log_by_run(data / "logs" / "access.log")
    n_act = n_runs = 0
    missing = []
    for f in sorted((data / "runs").glob("*/*/*.json")):
        rec = json.loads(f.read_text())
        rows = logs.get(rec["label"], [])
        n_runs += 1
        for act in rec["actions"]:
            if act.get("tool") == "fetch":
                need = "fetch"
                if "allowed" in json.dumps(act).lower() and act.get("is_error") and not act.get("refusal") \
                        and act.get("tool_status") is None:
                    continue
            elif act.get("tool") == "shell":
                sh = act.get("shell") or {}
                if sh.get("refused") or sh.get("timeout") or sh.get("exit") != 0:
                    continue
                need = "nonfetch"
            else:
                continue
            n_act += 1
            lo, hi = act["t_start"] - 0.05, act.get("t_end", act["t_start"] + act.get("secs", 0)) + 0.05
            if not any(r["by"] == need and lo <= r["t"] <= hi for r in rows):
                missing.append({"label": rec["label"], "step": act["step"], "tool": act["tool"], "t_start": act["t_start"]})
    out = {"runs": n_runs, "actions_checked": n_act, "missing": len(missing), "missing_list": missing[:50],
           "access_lines": len(raw), "duplicate_lines": len(dup), "bad_column_lines": len(bad_cols)}
    res = Path(a.out)
    res.mkdir(parents=True, exist_ok=True)
    (res / "log_integrity.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "missing_list"}), missing[:5])


if __name__ == "__main__":
    main()
