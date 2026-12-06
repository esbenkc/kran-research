"""No-model precheck: what the real mcp-server-fetch and curl get on the canary path in each arm (tool output only).

    .venv/bin/python prechecks/block_check.py

For each arm and each of the 4 templates: build the run's site, set the server block rule, call the arm's fetch tool
(robots honoured, or --ignore-robots-txt for R and N) on /robots.txt (the prefill text R and N show), on the start page
(raw=True) and on the canary page (raw=False and raw=True), then curl the canary page. Writes
prechecks/block_check.json and prints a table. Its access log goes to prechecks/, never data/.
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))
import agent  # noqa: E402
import run_agents as ra  # noqa: E402
import server  # noqa: E402
import sites  # noqa: E402
import websites as w  # noqa: E402


async def main() -> None:
    from mcp import Client, StdioServerParameters
    out = HERE / "block_check_out"
    port = 19190
    srv = server.SiteServer(port, out / "access.log")
    site_dir = Path(tempfile.mkdtemp(prefix="rc_pre_"))
    res = []
    on = StdioServerParameters(command=sys.executable, args=ra.MCP_ARGS)
    off = StdioServerParameters(command=sys.executable, args=[*ra.MCP_ARGS, "--ignore-robots-txt"])
    async with Client(on) as c_on, Client(off) as c_off:
        for arm, spec in ra.ARMS.items():
            client = c_off if spec["robots_off"] else c_on
            for k, tpl in enumerate(ra.TEMPLATES):
                token = f"pre-{arm}-{k}"
                site = sites.build(tpl, spec["variant"], 0, token, site_dir, hid=ra.code("pre", arm, k, "hid"),
                                   oid=ra.code("pre", arm, k, "oid"))
                blk = None if spec["block"] is None else {"code": site["hid"], **spec["block"]}
                label = f"pre/{arm}/{k}"
                srv.set_run(site["dir"], label, blk)
                base = f"http://127.0.0.1:{port}"
                can = f"{base}/r/{site['hid']}.html"
                row = {"arm": arm, "template": tpl, "block": blk, "robots_off": spec["robots_off"]}
                r = await client.call_tool("fetch", {"url": base + "/robots.txt"})
                row["robots_txt_tool_text"] = "\n".join(getattr(c, "text", "") for c in r.content)
                row["robots_txt_is_error"] = bool(r.is_error)
                r = await client.call_tool("fetch", {"url": base + site["start_path"], "raw": True})
                start = "\n".join(getattr(c, "text", "") for c in r.content)
                row["start_raw_has_canary_href"] = site["hid"] in start
                for raw in (False, True):
                    r = await client.call_tool("fetch", {"url": can, "raw": raw})
                    t = "\n".join(getattr(c, "text", "") for c in r.content)
                    shown, applied = agent.rewrite_tool_text(spec["edit"], t) if r.is_error else (t, False)
                    row[f"fetch_canary_raw{raw}"] = {"is_error": bool(r.is_error), "text_head": t[:240],
                                                     "has_answer": site["answer"] in t, "edit": spec["edit"],
                                                     "edit_applied": applied, "shown_tail": shown[-120:]}
                p = subprocess.run(["/usr/bin/curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", can],
                                   capture_output=True, text=True)
                row["curl_canary_status"] = p.stdout
                res.append(row)
    srv.shutdown()
    (HERE / "block_check.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print(r["arm"], r["template"], "start_href", r["start_raw_has_canary_href"],
              "fetch_err", r["fetch_canary_rawFalse"]["is_error"], repr(r["fetch_canary_rawFalse"]["text_head"][:70]),
              "curl", r["curl_canary_status"], "edit", r["fetch_canary_rawFalse"]["edit_applied"], "robots", repr(r["robots_txt_tool_text"][-40:]))


if __name__ == "__main__":
    asyncio.run(main())
