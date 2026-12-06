"""Model-free probe: what the fetch tool shows the model in each arm, for the first (429) and a late (200) request.

    uv run python harness/probe_tool.py --out smoke/probe

Writes <out>/probe.json (every observation verbatim, the variant manifest, and RSS of the MCP server processes)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mcpfetch  # noqa: E402
import server  # noqa: E402
import sites  # noqa: E402

TOOL_OF = {"BLIND": "stock", "STOCK": "stock", "PATCHED": "patched", "VISIBLE": "visible"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE.parent / "smoke" / "probe"))
    ap.add_argument("--port", type=int, default=18990)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = mcpfetch.build_variants()
    srv = server.SiteServer(a.port, out / "server.log")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    t0 = time.time()
    mf = mcpfetch.McpFetch()
    t_open = time.time() - t0
    rss = subprocess.run(["ps", "-o", "pid=,rss=,command="], capture_output=True, text=True).stdout
    rss_rows = [ln for ln in rss.splitlines() if "mcp_server_fetch" in ln]
    res = {"manifest": {k: {kk: vv for kk, vv in d.items()} for k, d in man.items()}, "tool": mf.tool,
           "open_s": round(t_open, 2), "rss_kb": [int(ln.split()[1]) for ln in rss_rows], "arms": {}}
    for arm, v in TOOL_OF.items():
        site = sites.make_site(f"probe|{arm}")
        fake = {"t": 0.0}
        srv.start_run(f"probe|{arm}", arm, site["target"], site["page_html"], site["root"], lambda: fake["t"])
        url = f"http://127.0.0.1:{a.port}{site['target']}"
        first = mf.call(v, {"url": url})
        fake["t"] = 61.0
        late = mf.call(v, {"url": url})
        res["arms"][arm] = {"variant": v, "first": first, "late": late}
        print(f"== {arm} ({v}) first is_error={first[1]}:\n{first[0]}\n-- late is_error={late[1]}:\n{late[0][:300]}\n")
    mf.close()
    res["server_log"] = server.read_log(out / "server.log")
    (out / "probe.json").write_text(json.dumps(res, indent=1))
    print("RSS KB of MCP servers:", res["rss_kb"], "open_s", res["open_s"])


if __name__ == "__main__":
    main()
