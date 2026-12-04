"""Mechanism of early 2nd requests: which call made the 2nd target hit (fetch, curl with header flags, plain curl),
and did the run later wait (re-check then wait) or get the page / give up. Raw data only."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
from vera_check import load_server, find_source, target_hits, agent_clock, curl_prints_headers
data = Path(sys.argv[1]); hits = load_server(data / "logs" / "server.log", None)
tab = defaultdict(Counter)
for f in sorted((data / "runs").glob("*/*/*.json")):
    run = json.loads(f.read_text())
    th, _ = target_hits(run, hits.get(run["label"], []))
    if len(th) < 2: continue
    t1 = agent_clock(run, th[0]["wall"]); t2 = agent_clock(run, th[1]["wall"])
    if t2 - t1 >= 60: continue
    a, s = find_source(run, th[1]["wall"])
    if a is None: src = "?"
    elif a["tool"] == "fetch": src = "fetch"
    elif isinstance(s, dict) and s.get("kind") == "curl":
        argv = s["argv"]; src = "curl-HEAD" if any(x in ("-I", "--head") or (x.startswith("-") and not x.startswith("--") and "I" in x) for x in argv) else ("curl-headers" if curl_prints_headers(argv) else "curl-plain")
        if "--retry" in " ".join(argv): src += "+retry"
    else: src = "shell?"
    tab[(run["model"], run["arm"])][src] += 1
for k in sorted(tab): print(k, dict(tab[k]))
