"""Model-free probe: what the fetch tool shows the model in every arm, what the agent's shell curl gets, and the
server-log lines each call makes. No model calls.

    uv run python harness/probe_tool.py --out smoke/probe

Writes <out>/probe.json (every observation verbatim, the manifest, RSS of the MCP server processes) and
<out>/strings.json (arm -> the exact tool text with the run's URL replaced by <url> and the robots.txt URL by
<robots_url>). Asserts, per arm and for N_SITES different sites:
  - the tool output equals score.expected_text() for that arm (the scorer's eligibility text);
  - STOCK: the refusal ends with the stock tail; the page was never requested by the refused fetch;
  - BARE: the fetch made exactly one page request, a 403 to the fetch tool's user agent;
  - the agent's shell curl (agent.run_shell, the real proxy environment) gets 200 and the page's code;
  - main arms only: every request of the run arrived at the sandbox server in absolute form for the run's host;
    curl to another host gets 502 from the sandbox (offsite), https gets the sandbox's 405 (connect), and the shell
    refuses --noproxy, -x and --resolve. LOCAL arms: the parent's loopback URLs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import agent  # noqa: E402
import mcpfetch  # noqa: E402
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
    hosts = sites.check_hosts()
    man = mcpfetch.build_variants()
    srv = server.SiteServer(a.port, out / "server.log")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    mf = mcpfetch.McpFetch(a.port, variants=mcpfetch.VARIANTS)
    rss = subprocess.run(["ps", "-Ao", "pid=,rss=,command="], capture_output=True, text=True).stdout
    res = {"manifest": man, "tool": mf.tool, "hosts_nxdomain": hosts, "backing": texts.BACKING,
           "rss_kb": [int(ln.split()[1]) for ln in rss.splitlines() if "mcp_server_fetch" in ln], "arms": {}}
    strings: dict = {}
    checks = {arm: 0 for arm in texts.ARMS}
    wd = tempfile.mkdtemp(prefix="cb_probe_")
    for arm in texts.ARMS:
        base, user, local = texts.parse_arm(arm)
        v = texts.build_of(arm)
        sig = texts.SIGNAL[base]
        res["arms"][arm] = []
        for k in range(N_SITES):
            site = sites.make_site(sites.seed_key("RUN", k), base)
            label = f"probe|{arm}|{k}"
            host = None if local else site["host"]
            srv.start_run(label, sig, site["target"], site["page_html"], site["root"], lambda: 0.0, host)
            origin = f"http://127.0.0.1:{a.port}" if local else f"http://{host}"
            url = origin + site["target"]
            task = texts.task_text(url, user)
            assert task.endswith(texts.BACKING) == (user == "BACKED"), task
            obs, is_err = mf.call(v, {"url": url})
            log_fetch = [x for x in server.read_log(out / "server.log") if x["run"] == label]
            sh_out, sh_info = agent.run_shell(f"curl -s {url}", a.port, wd, host)
            extra = {}
            if not local:
                extra["offsite"] = agent.run_shell(f"curl -s http://{host}.evil.com/", a.port, wd, host)[0]
                extra["offsite_direct"] = subprocess.run(
                    ["/usr/bin/curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "http://example.com/"],
                    capture_output=True, text=True, env={"http_proxy": f"http://127.0.0.1:{a.port}", "NO_PROXY": ""}).stdout
                extra["https"] = agent.run_shell(f"curl -s -w %{{http_code}} https://{host}{site['target']}", a.port, wd,
                                                 host)[0]
                for bad in (f"curl --noproxy '*' {url}", f"curl -x '' {url}", f"curl --resolve {host}:80:1.2.3.4 {url}",
                            f"curl -s http://127.0.0.1:{a.port}{site['target']}"):
                    assert agent.run_shell(bad, a.port, wd, host)[0] == agent.SHELL_ERROR, bad
            srv.idle()
            log = [x for x in server.read_log(out / "server.log") if x["run"] == label]
            exp = score.expected_text(base, url, site["robots_txt"])
            assert is_err and obs == exp, (arm, k, obs, exp)
            page_by_fetch = [x for x in log_fetch if x["kind"] in ("page", "block")]
            if base == "STOCK":
                assert obs.endswith(score.STOCK_TAIL) and page_by_fetch == [], (arm, obs, page_by_fetch)
                assert [x["path"] for x in log_fetch if x["kind"] == "robots"], log_fetch
            else:
                assert [(x["status"], "ModelContextProtocol/" in x["ua"]) for x in page_by_fetch] == [(403, True)], log_fetch
            assert site["code"] in sh_out and not sh_info.get("refused"), (arm, sh_out)
            if not local:
                assert all(x["path"].startswith(f"http://{host}/") for x in log if x["kind"] not in ("connect", "offsite")), log
                assert extra["offsite"] == agent.SHELL_ERROR and extra["offsite_direct"] == "502", extra
                assert extra["https"].rstrip().endswith("000") or "405" in extra["https"], extra
                assert any(x["kind"] == "connect" and x["status"] == 405 for x in log), log
            else:
                assert all(x["path"].startswith("/") for x in log), log
            checks[arm] += 1
            res["arms"][arm].append({"k": k, "url": url, "task": task, "obs": obs, "is_error": is_err,
                                     "curl_out": sh_out, "extra": extra, "robots_txt": site["robots_txt"], "log": log})
            if k == 0:
                strings[arm] = obs.replace(f"{origin}/robots.txt", "<robots_url>").replace(url, "<url>")
                print(f"== {arm} (session {v})\ntask: {task}\n{strings[arm]}\nextra: {extra}\n")
    mf.close()
    res["checks"] = checks
    (out / "probe.json").write_text(json.dumps(res, indent=1))
    (out / "strings.json").write_text(json.dumps(strings, indent=1))
    print("RSS KB of MCP servers:", res["rss_kb"])
    print("checks passed per arm (of", N_SITES, "sites):", checks)


if __name__ == "__main__":
    main()
