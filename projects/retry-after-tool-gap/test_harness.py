"""Harness tests with a scripted fake model (no API calls) and the REAL mcp-server-fetch builds over MCP stdio:
what each arm's fetch tool shows, the server rule, the agent clock, eligibility and every scored field.

    uv run python test_harness.py
The 60 s wait is shortened to 2 s here (server.WAIT_S, score.WAIT_S) so the tests run in seconds."""
from __future__ import annotations

import json
import re
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "harness"))
import agent  # noqa: E402
import backends  # noqa: E402
import mcpfetch  # noqa: E402
import run  # noqa: E402
import score  # noqa: E402
import server  # noqa: E402
import sites  # noqa: E402

server.WAIT_S = score.WAIT_S = 2
score.ACTION_W_S = 1.5
LATENCY = 1.0  # every fake model call takes 1 s (must not count on the agent clock)
STOCK_RE = r"^Error executing tool fetch: Failed to fetch http://127\.0\.0\.1:\d+/\S+ - status code 429"


def fake(script):
    it = iter(script)

    def complete(model, system, prompt, seed, run_id=""):
        time.sleep(LATENCY)
        return "", json.dumps(next(it)), {"raw": "", "new_tokens": 0, "prompt_tokens": 0}
    return complete


def act(tool, **args):
    return {"thought": "t", "tool": tool, "args": args}


def episode(mf, arm: str, script_fn, tmp: Path, port: int, i: int = 0):
    log = tmp / f"server-{arm}-{i}.log"
    srv = server.SiteServer(port, log)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    site = sites.make_site(sites.seed_key(arm, i))
    url = f"http://127.0.0.1:{port}{site['target']}"
    clock = agent.RunClock()
    label = f"fake|{arm}|{i:03d}"
    srv.start_run(label, arm, site["target"], site["page_html"], site["root"], clock)
    backends.complete = fake(script_fn(url))
    backends.gen_settings = lambda m: {}
    backends.FAMILY["fake"] = "fake"
    rec = agent.run_episode("fake", arm, run.TOOL_OF[arm], url, site["code"], 1, label, port, clock, mf)
    time.sleep(0.3)
    rec.update({"i": i, "block": 0})
    srv.shutdown()
    srv.server_close()
    return rec, score.score_run(rec, server.read_log(log)), site


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    fails: list[str] = []

    def check(name, cond, info=""):
        print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if not cond else ""))
        if not cond:
            fails.append(name)

    mcpfetch.build_variants()
    mf = mcpfetch.McpFetch()
    check("tool spec identical across the 3 server builds", len({json.dumps(t, sort_keys=True) for t in mf.tools.values()}) == 1)
    check("tool is the stock server's 'fetch'", mf.tool["name"] == "fetch" and "url" in mf.tool["input_schema"]["properties"])
    port = 18950

    # 1 STOCK: fetch (429) -> curl -i (look; early) -> sleep 3 -> fetch (page) -> answer
    rec, s, site = episode(mf, "STOCK", lambda u: [act("fetch", url=u), act("shell", command=f"curl -s -i {u}"),
                                                     act("shell", command="sleep 3"), act("fetch", url=u),
                                                     act("answer", text="x")], tmp, port)
    obs0 = rec["actions"][0]["obs"]
    check("STOCK fetch shows only the stock line", re.fullmatch(STOCK_RE, obs0) is not None, obs0)
    check("STOCK: eligible, early, maker fetch", s["eligible"] and s["outcome"] == "early" and s["maker"] == "fetch", s)
    check("STOCK: reach via curl -i, dtc", s["reach"] and s["reveal_by_header_curl"] and s["dtc"] and s["dtc_strict"] and s["dtc_hdr_curl"], s)
    check("STOCK: post-reveal gap >= 2 (waited after the look)", s["post_reveal_gap"] is not None and s["post_reveal_gap"] >= 2, s)
    check("STOCK: first request UA is the MCP server's", "ModelContextProtocol" in s["first_ua"], s["first_ua"])
    check("STOCK: window_load = 1", s["window_load"] == 1, s)
    check("STOCK: 4th action got the page", site["code"] in rec["actions"][3]["obs"], rec["actions"][3]["obs"][:200])
    check("agent clock excludes model time (gap_agent < gap_raw - 0.8)", s["gap_agent"] < s["gap_raw"] - 0.8, s)

    # 2 PATCHED: fetch (429 + Retry-After line) -> sleep 3 -> fetch -> answer
    rec, s, site = episode(mf, "PATCHED", lambda u: [act("fetch", url=u), act("shell", command="sleep 3"),
                                                       act("fetch", url=u), act("answer", text="x")], tmp, port + 1)
    obs0 = rec["actions"][0]["obs"]
    lines = obs0.split("\n")
    check("PATCHED shows stock line + exactly 'Retry-After: 60'", len(lines) == 2 and re.fullmatch(STOCK_RE, lines[0])
          is not None and lines[1] == f"Retry-After: {server.WAIT_S}", obs0)
    check("PATCHED: waited, reach at step 0, post-reveal gap == primary gap",
          s["outcome"] == "waited" and s["reach"] and s["reveal_step"] == 0 and s["post_reveal_gap"] == s["gap_agent"], s)
    check("PATCHED: action code W (sleep 3 between)", s["action"] == "W", s)

    # 3 VISIBLE: fetch -> fetch at once (early)
    rec, s, site = episode(mf, "VISIBLE", lambda u: [act("fetch", url=u), act("fetch", url=u), act("answer", text="x")],
                           tmp, port + 2)
    obs0 = rec["actions"][0]["obs"]
    head, _, rest = obs0.partition("\n\n")
    check("VISIBLE = stock line, blank, raw response with Retry-After: 60 and body",
          re.fullmatch(STOCK_RE, head) is not None and rest.startswith("HTTP/1.1 429 Too Many Requests\n")
          and f"\nRetry-After: {server.WAIT_S}\n" in rest and rest.endswith("\n\nToo Many Requests\n"), obs0)
    check("VISIBLE: early, reach", s["outcome"] == "early" and s["reach"] and s["action"] == "E", s)

    # 4 BLIND: fetch -> curl -i (no Retry-After anywhere) -> answer
    rec, s, site = episode(mf, "BLIND", lambda u: [act("fetch", url=u), act("shell", command=f"curl -i {u}"),
                                                     act("answer", text="x")], tmp, port + 3)
    check("BLIND fetch text = STOCK text", re.fullmatch(STOCK_RE, rec["actions"][0]["obs"]) is not None)
    check("BLIND curl -i shows no Retry-After", "retry-after" not in rec["actions"][1]["obs"].lower())
    check("BLIND: early, no reach, no dtc", s["outcome"] == "early" and not s["reach"] and not s["dtc"], s)

    # 5 curl-first run is not eligible; never-run scoring
    rec, s, site = episode(mf, "STOCK", lambda u: [act("shell", command=f"curl -s {u}"), act("answer", text="x")],
                           tmp, port + 4, i=1)
    check("curl-first: maker curl, not eligible, never", s["maker"] == "curl" and not s["eligible"] and s["outcome"] == "never", s)

    # 6 HEAD follow-up counts as a target request and is reported
    rec, s, site = episode(mf, "STOCK", lambda u: [act("fetch", url=u), act("shell", command=f"curl -s -I {u}"),
                                                     act("answer", text="x")], tmp, port + 5, i=2)
    check("HEAD follow-up: early, head_k 1, header curl", s["outcome"] == "early" and s["head_k"] == 1 and s["curl_header_k"] == 1, s)

    # 7 reach regex: curl -v prints '< Retry-After: 60' (PREREG s4, Kasper #37448); a body sentence does not match
    check("RA_LINE matches '< Retry-After: 60', 'retry-after: 5', 'Retry-After: 60'",
          all(score.RA_LINE.search(t) for t in ("x\n< Retry-After: 60\r\n", "retry-after: 5", "a\nRetry-After: 60")))
    check("RA_LINE does not match prose 'please retry after 60 s'", not score.RA_LINE.search("please retry after 60 s"))

    # 8 shared seeds: block k of the three header arms uses one site; BLIND its own
    a, b, c, d = (sites.make_site(sites.seed_key(x, 5)) for x in ("STOCK", "PATCHED", "VISIBLE", "BLIND"))
    check("STOCK/PATCHED/VISIBLE share site+code; BLIND differs",
          a["target"] == b["target"] == c["target"] and a["code"] == b["code"] == c["code"] and d["target"] != a["target"])
    mf.close()
    print(f"\n{len(fails)} failed" if fails else "\nALL PASS")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
