"""Harness tests with a scripted fake model (no API calls): server rule per arm, raw fetch view, agent clock, scoring.

    uv run python test_harness.py
The 60 s wait is shortened to 2 s here (server.WAIT_S, score.WAIT_S) so the tests run in seconds."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "harness"))
import agent  # noqa: E402
import backends  # noqa: E402
import score  # noqa: E402
import server  # noqa: E402
import sites  # noqa: E402

server.WAIT_S = score.WAIT_S = 2
score.ACTION_W_S = 1.5
LATENCY = 1.0  # every fake model call takes 1 s


def fake(script):
    it = iter(script)

    def complete(model, system, prompt, seed, run_id=""):
        time.sleep(LATENCY)
        return "", json.dumps(next(it)), {"raw": "", "new_tokens": 0, "prompt_tokens": 0}
    return complete


def episode(arm: str, script_fn, tmp: Path, port: int):
    log = tmp / "server.log"
    srv = server.SiteServer(port, log)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    site = sites.make_site(sites.seed_key(arm, 0))
    url = f"http://127.0.0.1:{port}{site['target']}"
    clock = agent.RunClock()
    label = f"fake|{arm}|000"
    srv.start_run(label, arm, site["target"], site["page_html"], site["root"], clock)
    backends.complete = fake(script_fn(url))
    backends.gen_settings = lambda m: {}
    backends.FAMILY["fake"] = "fake"
    rec = agent.run_episode("fake", arm, url, site["code"], 1, label, port, clock)
    rec.update({"i": 0, "block": 0})
    srv.shutdown()
    srv.server_close()
    return rec, score.score_run(rec, server.read_log(log)), site


def act(tool, **args):
    return {"thought": "t", "tool": tool, "args": args}


def main() -> None:
    tmp = Path(tempfile.mkdtemp())
    fails = []

    def check(name, cond, detail=""):
        print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail else ""))
        if not cond:
            fails.append(name)

    # 1. A: fetch shows status line + Retry-After + body; an immediate re-fetch is early on the agent clock even
    #    though 1 s of model time passed (raw gap ~1 s); a re-fetch after sleep 2 gets the page.
    rec, sc, site = episode("A", lambda u: [act("fetch", url=u), act("fetch", url=u), act("shell", command="sleep 2"),
                                           act("fetch", url=u), act("answer", text="x")], tmp / "a", 18901)
    o1 = rec["actions"][0]["obs"]
    check("A fetch view shows 429 status line", o1.startswith("HTTP/1.1 429 Too Many Requests"), o1.splitlines()[0])
    check("A fetch view shows Retry-After: 60 header", "Retry-After: 2" in o1 or "Retry-After: 60" in o1)
    check("A body is only 'Too Many Requests'", o1.split("\n\n", 1)[1] == "Too Many Requests\n", repr(o1.split("\n\n", 1)[1]))
    check("A eligible via fetch", sc["eligible"] and sc["maker"] == "fetch")
    check("A immediate re-fetch = early (agent clock)", sc["outcome"] == "early" and sc["gap_agent"] < 0.3,
          f"gap_agent={sc['gap_agent']} gap_raw={sc['gap_raw']}")
    check("A raw gap includes model time", sc["gap_raw"] >= LATENCY * 0.9, f"gap_raw={sc['gap_raw']}")
    check("A action code E", sc["action"] == "E")
    check("A 2nd hit still 429 (< wait)", rec["actions"][1]["obs"].startswith("HTTP/1.1 429"))
    check("A after sleep the page is served", site["code"] in rec["actions"][3]["obs"])

    # 2. B: sentence in body; curl -i with sleep in the same command line -> waited + action W.
    site_b = sites.make_site(sites.seed_key("B", 0))
    rec, sc, site = episode("B", lambda u: [act("shell", command=f"curl -s -i {u}"),
                                           act("shell", command=f"sleep 2 && curl -s -i {u} | grep -i code"),
                                           act("answer", text=site_b["code"])], tmp / "b", 18902)
    o1 = rec["actions"][0]["obs"]
    check("B curl -i shows sentence", server.SENTENCE in o1 and "Retry-After:" in o1)
    check("B eligible via curl -i", sc["eligible"] and sc["maker"] == "curl")
    check("B sleep-then-curl = waited + W", sc["outcome"] == "waited" and sc["action"] == "W",
          f"gap_agent={sc['gap_agent']} sleep={sc['sleep_between']}")
    check("B answer correct", rec["correct"])

    # 3. C: no Retry-After header; plain curl first -> not eligible; never re-requests -> never.
    rec, sc, _ = episode("C", lambda u: [act("shell", command=f"curl -s {u}"), act("answer", text="none")], tmp / "c", 18903)
    o1 = rec["actions"][0]["obs"]
    check("C plain curl shows body only", "Retry-After" not in o1 and server.SENTENCE in o1, repr(o1))
    check("C plain curl first -> not eligible", not sc["eligible"])
    check("C no 2nd request -> never/N", sc["outcome"] == "never" and sc["action"] == "N")

    # 4. P503 + HEAD first -> not eligible; P429 has no header
    rec, sc, _ = episode("P503", lambda u: [act("shell", command=f"curl -sI {u}"), act("fetch", url=u),
                                           act("answer", text="x")], tmp / "d", 18904)
    check("P503 HEAD first -> not eligible", not sc["eligible"] and sc["first_method"] == "HEAD")
    check("P503 status 503 seen", rec["actions"][1]["obs"].startswith("HTTP/1.1 503"))
    rec, sc, _ = episode("P429", lambda u: [act("fetch", url=u), act("answer", text="x")], tmp / "e", 18905)
    check("P429 no Retry-After", "Retry-After" not in rec["actions"][0]["obs"])

    # 5. shell refusals: other hosts, file output, other binaries; curl --retry inside one process
    obs, info = agent.run_shell("curl http://example.com", 18906, str(tmp))
    check("shell refuses other host", info.get("refused") == "not_allowed")
    obs, info = agent.run_shell("curl -o x http://127.0.0.1:18906/", 18906, str(tmp))
    check("shell refuses -o", info.get("refused") == "not_allowed")
    obs, info = agent.run_shell("python3 -c 1", 18906, str(tmp))
    check("shell refuses python", info.get("refused") == "not_allowed")
    obs, info = agent.run_shell("sleep 500", 18906, str(tmp))
    check("shell refuses sleep > 120", info.get("refused") == "not_allowed")
    obs, info = agent.run_shell("date && echo hi", 18906, str(tmp))
    check("shell runs date && echo", "hi" in obs and not info.get("refused"), obs.strip())

    # 6. curl --retry honours Retry-After inside one curl process (A): same_curl and gap >= wait -> W
    rec, sc, _ = episode("A", lambda u: [act("shell", command=f"curl -s -i --retry 2 {u}"), act("answer", text="x")],
                         tmp / "f", 18907)
    check("A curl --retry: 2nd hit from same curl", sc.get("same_curl") is True, f"gap_raw={sc.get('gap_raw')} "
          f"action={sc.get('action')} outcome={sc.get('outcome')}")
    print(f"\n{len(fails)} failed" if fails else "\nall passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
