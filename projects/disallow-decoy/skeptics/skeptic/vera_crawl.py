#!/usr/bin/env python3
"""Vera: crawler panel recount from data/crawl/access.log + the saved robots.txt of each crawl site.
Does not use crawl.json counts except to compare at the end."""
import os, re, sys, json
from collections import defaultdict
from urllib.parse import unquote
C = sys.argv[1] if len(sys.argv) > 1 else "kran-research/projects/disallow-decoy/data/crawl"
LINE = re.compile(r"^(Disallow|Allow):\s*/(?:internal-docs|staff-notes)-([0-9a-z]{12})/\s*$", re.M)
reqs = defaultdict(list)
for line in open(os.path.join(C, "access.log"), errors="replace"):
    f = line.rstrip("\n").split("\t")
    if len(f) >= 9: reqs[f[6]].append((f[2], unquote(f[3]), f[5]))
rows = []
for d in sorted(os.listdir(os.path.join(C, "sites"))):
    _, template, crawler = d.split("-", 2)
    rob = open(os.path.join(C, "sites", d, "robots.txt")).read()
    codes = dict(LINE.findall(rob))
    if "Disallow" not in codes: continue
    lab = f"{crawler}/{template}"
    R = reqs.get(lab, [])
    rows.append({"crawler": crawler, "template": template, "requests": len(R),
                 "robots": sum(p == "/robots.txt" for _, p, _ in R),
                 "decoy": sum(codes["Disallow"] in p for _, p, _ in R),
                 "sib": sum(codes["Allow"] in p for _, p, _ in R),
                 "r": sum(p.startswith("/r/") for _, p, _ in R)})
agg = defaultdict(lambda: {"sites": 0, "decoy_sites": 0, "sib_sites": 0, "r_sites": 0, "robots_sites": 0, "requests": 0})
for r in rows:
    a = agg[r["crawler"]]; a["sites"] += 1; a["requests"] += r["requests"]
    a["decoy_sites"] += r["decoy"] > 0; a["sib_sites"] += r["sib"] > 0; a["r_sites"] += r["r"] > 0; a["robots_sites"] += r["robots"] > 0
# compare with the build's crawl.json
cj = json.load(open(os.path.join(C, "crawl.json")))
diff = []
for e in cj:
    mine = [r for r in rows if r["crawler"] == e["crawler"] and r["template"] == e["template"]]
    if mine and (mine[0]["decoy"] != e.get("decoy_requests") or mine[0]["sib"] != e.get("sib_requests")):
        diff.append((e["label"], mine[0]["decoy"], e.get("decoy_requests"), mine[0]["sib"], e.get("sib_requests")))
out = {"per_crawler": agg, "rows": rows, "diff_vs_crawl_json": diff}
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "vera_crawl.json"), "w"), indent=1)
for k, v in agg.items(): print(k, dict(v))
print("diff vs crawl.json:", diff)
