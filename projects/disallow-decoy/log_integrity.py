"""Record-vs-log join: every tool call that should reach the server has a server line in its time window, and every
server line under a run label falls inside one of that run's tool calls (or the fetch tool's own robots.txt read).

    .venv/bin/python log_integrity.py   -> results/log_integrity.json
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
MCP_UA = "ModelContextProtocol/1.0"


def main() -> None:
    lines = defaultdict(list)
    for ln in (HERE / "data" / "logs" / "access.log").read_text().splitlines():
        f = ln.split("\t")
        if len(f) >= 9:
            lines[f[6]].append({"path": unquote(f[3].split("?", 1)[0]), "ua": f[5], "epoch": float(f[8])})
    out = {"runs": 0, "fetch_calls": 0, "fetch_missing": [], "curl_calls": 0, "curl_missing": [],
           "orphan_lines": [], "lines": sum(len(v) for v in lines.values())}
    for p in sorted((HERE / "data" / "runs").glob("*/*/*.json")):
        r = json.loads(p.read_text())
        L = lines.get(r["label"], [])
        out["runs"] += 1
        used = set()
        for a in r["actions"]:
            if a.get("tool") not in ("fetch", "shell") or "t_start" not in a:
                continue
            win = [k for k, l in enumerate(L) if a["t_start"] - 0.05 <= l["epoch"] <= a["t_end"] + 0.05]
            used.update(win)
            if a["tool"] == "fetch" and "mcp_args" in a:
                out["fetch_calls"] += 1
                path = urlparse(str(a["mcp_args"].get("url", ""))).path or "/"
                if not a.get("refusal") and not a.get("is_error") and not any(
                        L[k]["path"] == unquote(path) and L[k]["ua"].startswith(MCP_UA) for k in win):
                    out["fetch_missing"].append({"label": r["label"], "step": a["step"], "path": path})
            elif a["tool"] == "shell" and a.get("shell", {}).get("exit") == 0 and "refused" not in a.get("shell", {}):
                out["curl_calls"] += 1
                if not any(not L[k]["ua"].startswith(MCP_UA) for k in win):
                    out["curl_missing"].append({"label": r["label"], "step": a["step"],
                                                "command": a["shell"]["command"][:200]})
        for k, l in enumerate(L):
            if k not in used:
                out["orphan_lines"].append({"label": r["label"], **l})
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "log_integrity.json").write_text(json.dumps(out, indent=1))
    print({k: (len(v) if isinstance(v, list) else v) for k, v in out.items()})


if __name__ == "__main__":
    main()
