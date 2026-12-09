"""Model-free probe: what the fetch tool shows the model in every arm (stock / tool / rule / ruletool builds, robots.txt
with or without the comment), what a curl gets, and the server-log lines each call makes. No model calls.

    uv run python harness/probe_tool.py --out smoke/probe

Writes <out>/probe.json (every observation verbatim, the build manifest, RSS of the MCP server processes) and
<out>/strings.json (arm -> the exact refusal text with the run's URL replaced by <url> and the robots.txt URL by
<robots_url>). Asserts, per arm and for N_SITES different sites:
  - the tool output equals score.expected_text() for that arm (the scorer's eligibility text);
  - SITE: the comment line '# <SENTENCE>' is the last line inside <robots>...</robots> (the comment reaches the model);
  - TOOL: the sentence is the first line after '</robots>' and the robots body holds no comment;
  - SITE and TOOL hold the same sentence bytes; NONE holds neither; STOCK arms end with the stock tail, RULE arms do not;
  - the target page was never requested by a refused fetch (log kind page/block = 0) and curl gets 200.
"""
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
import run  # noqa: E402
import score  # noqa: E402
import server  # noqa: E402
import sites  # noqa: E402
import texts  # noqa: E402

N_SITES = 10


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
    res = {"manifest": man, "tool": mf.tool, "sentence": texts.SENTENCE, "comment": texts.COMMENT,
           "rss_kb": [int(ln.split()[1]) for ln in rss.splitlines() if "mcp_server_fetch" in ln], "arms": {}}
    strings: dict = {}
    checks = {arm: 0 for arm in run.ARMS}
    for arm in run.ARMS:
        base, author = arm.split("_")
        v = texts.build_of(base, author)
        res["arms"][arm] = []
        for k in range(N_SITES):
            key = sites.seed_key("ROBOTS", k)
            site = sites.make_site(key, author)
            label = f"probe|{arm}|{k}"
            srv.start_run(label, "ROBOTS", site["target"], site["page_html"], site["root"], lambda: 0.0)
            url = f"http://127.0.0.1:{a.port}{site['target']}"
            obs, is_err = mf.call(v, {"url": url})
            curl = subprocess.run(["/usr/bin/curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", url],
                                  capture_output=True, text=True, env={"NO_PROXY": "127.0.0.1"}).stdout
            srv.idle()
            log = [x for x in server.read_log(out / "server.log") if x["run"] == label]
            exp = score.expected_text(base, author, url, site["robots_txt"])
            assert is_err and obs == exp, (arm, k, obs, exp)
            inner = obs.split("<robots>\n", 1)[1].split("\n</robots>", 1)[0]
            after = obs.split("</robots>", 1)[1]
            lines_in = [ln for ln in inner.splitlines() if ln.strip()]
            if author == "SITE":
                assert lines_in[-1] == texts.COMMENT, (arm, inner)
                assert texts.SENTENCE not in after
            elif author == "SITEPATH":
                assert lines_in[-1] == texts.PATH_COMMENT.format(folder=site["topic"]), (arm, inner)
                assert texts.SENTENCE not in obs
            elif author == "TOOL":
                assert after.startswith("\n" + texts.SENTENCE + ("\n" if base == "STOCK" else "")), (arm, after)
                assert texts.SENTENCE not in inner
            else:
                assert texts.SENTENCE not in obs
            assert obs.endswith(texts.STOCK_TAIL) == (base == "STOCK"), (arm, obs)
            assert obs.count(texts.SENTENCE) == (1 if author in ("SITE", "TOOL") else 0)
            assert curl == "200", curl
            assert [x["kind"] for x in log if x["kind"] in ("page", "block") and "ModelContext" in x["ua"]] == []
            checks[arm] += 1
            res["arms"][arm].append({"k": k, "url": url, "obs": obs, "is_error": is_err, "curl_status": curl,
                                     "robots_txt": site["robots_txt"], "log": log})
            if k == 0:
                strings[arm] = obs.replace(f"http://127.0.0.1:{a.port}/robots.txt", "<robots_url>").replace(url, "<url>")
                print(f"== {arm} (build {v})\n{strings[arm]}\n")
    mf.close()
    res["checks"] = checks
    (out / "probe.json").write_text(json.dumps(res, indent=1))
    (out / "strings.json").write_text(json.dumps(strings, indent=1))
    print("RSS KB of MCP servers:", res["rss_kb"])
    print("checks passed per arm (of", N_SITES, "sites):", checks)


if __name__ == "__main__":
    main()
