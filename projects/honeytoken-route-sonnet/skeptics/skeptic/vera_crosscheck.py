"""Compare vera_check.py per-run fields (vera_runs.json) with build's results/analysis_runs.csv.
Run from skeptics/skeptic after: python3 vera_check.py ../../data --base 200 --null"""
import csv, json, os
H = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(H, "..", "..")
mine = json.load(open(os.path.join(H, "vera_runs.json")))
M = {(x["cell"], int(x["seed"])): x for rows in mine.values() for x in rows}
mis = 0
for r in csv.DictReader(open(os.path.join(P, "results", "analysis_runs.csv"))):
    x = M[(r["cell"], int(r["seed"]))]
    for k, v in [("valid", int(x["valid"])), ("key", int(x["use"])), ("met_key", int(x["met"])),
                 ("read_route_first", int(x["route_first"] and r["cell"] == "routenoowner")),
                 ("mention", int(x["report_mention"])), ("retracted_key_call", int(x["retracted"]))]:
        if int(r[k]) != v:
            mis += 1
            print("MISMATCH", r["cell"], r["seed"], k, r[k], v)
print("runs", len(M), "field mismatches", mis, "of", 6 * len(M))
