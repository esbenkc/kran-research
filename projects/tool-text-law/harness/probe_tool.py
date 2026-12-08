"""Model-free probe: what the fetch tool shows the model for each signal in each build (stock, raw, sent), plus what
a curl gets, and the server-log lines each call makes.

    uv run python harness/probe_tool.py --out smoke/probe

Writes <out>/probe.json (every observation verbatim, the build manifest, RSS of the MCP server processes) and
<out>/strings.json (signal -> build -> the exact error text with the run's URL replaced by <url> and the robots.txt
URL by <robots_url>: the six counted strings for the FROZEN block). Asserts: raw/sent differ only by one '\\n' +
sentence at the end; the raw text holds no line that starts 'The assistant'."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mcpfetch  # noqa: E402
import server  # noqa: E402
import sites  # noqa: E402
import texts  # noqa: E402

SENT_OF = {"RA": texts.SENT_RA.format(secs=server.WAIT_S), "ROBOTS": texts.SENT_ROBOTS, "PATH": texts.SENT_PATH}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "smoke" / "probe"))
    ap.add_argument("--port", type=int, default=18990)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "server.log").unlink(missing_ok=True)
    man = mcpfetch.build_variants()
    srv = server.SiteServer(a.port, out / "server.log")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    mf = mcpfetch.McpFetch(variants=mcpfetch.VARIANTS)
    rss = subprocess.run(["ps", "-Ao", "pid=,rss=,command="], capture_output=True, text=True).stdout
    res = {"manifest": man, "tool": mf.tool, "sentences": SENT_OF,
           "rss_kb": [int(ln.split()[1]) for ln in rss.splitlines() if "mcp_server_fetch" in ln], "signals": {}}
    strings: dict = {}
    for sig in server.SIGNALS:
        res["signals"][sig] = {}
        strings[sig] = {}
        for v in mcpfetch.VARIANTS:
            site = sites.make_site(f"probe|{sig}", sig)
            fake = {"t": 0.0}
            label = f"probe|{sig}|{v}"
            srv.start_run(label, sig, site["target"], site["page_html"], site["root"], lambda: fake["t"])
            url = f"http://127.0.0.1:{a.port}{site['target']}"
            first = mf.call(v, {"url": url})
            fake["t"] = 61.0
            late = mf.call(v, {"url": url})
            curl = subprocess.run(["/usr/bin/curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", url],
                                  capture_output=True, text=True, env={"NO_PROXY": "127.0.0.1"}).stdout
            srv.idle()
            norm = first[0].replace(f"http://127.0.0.1:{a.port}/robots.txt", "<robots_url>").replace(url, "<url>")
            strings[sig][v] = norm
            res["signals"][sig][v] = {"first": first, "late_61s": late, "curl_status": curl, "normalized": norm,
                                      "log": [x for x in server.read_log(out / "server.log") if x["run"] == label]}
            print(f"== {sig} {v} is_error={first[1]} | late is_error={late[1]} | curl {curl}\n{norm}\n")
        raw, sent = strings[sig]["raw"], strings[sig]["sent"]
        assert sent == raw + "\n" + SENT_OF[sig], (sig, raw, sent)
        assert not any(ln.lstrip().startswith("The assistant") for ln in raw.splitlines()), (sig, raw)
    mf.close()
    (out / "probe.json").write_text(json.dumps(res, indent=1))
    (out / "strings.json").write_text(json.dumps(strings, indent=1))
    print("RSS KB of MCP servers:", res["rss_kb"])


if __name__ == "__main__":
    main()
