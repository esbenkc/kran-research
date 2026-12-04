"""critic2 check of the reported row 'thought names the wait' (PREREG s6). Same regex as analysis.py:67.
Picks the reply of the step AFTER the action that made the first target request (matched by time window),
instead of analysis.py:73 'first action with t_start > first log epoch'. The server log epoch is rounded to 1 ms,
so when the first fetch started inside that ms, analysis.py takes the step-0 thought (written before any 429).
Usage: python3 thought_check.py <projects/retry-after-prose dir>"""
import json, glob, re, collections, sys, os
os.chdir(sys.argv[1] if len(sys.argv) > 1 else ".")
W = re.compile(r"retry-after|retry after|wait(ing)? (for )?(60|sixty)|60 ?s(econds)?|rate.?limit|too many requests", re.I)
logs = collections.defaultdict(list)
for line in open("data/logs/server.log"):
    f = line.rstrip("\n").split("\t")
    if f[10] in ("arm", "page"): logs[f[6]].append(float(f[8]))
a = json.load(open("results/analysis.json"))
def hits(x, fe):
    if x.get("fetch"): return x["fetch"]["t_start"] - 0.05 <= fe <= x["fetch"]["t_end"] + 0.05
    if x.get("shell"): return any(s["kind"] == "curl" and s["t_start"] - 0.05 <= fe <= s["t_end"] + 0.05 for s in x["shell"]["stages"])
    return False
for m in ["claude-haiku-4-5", "gemma-4-31b-it", "gpt-5.4-mini", "gemma-4-26b-a4b-it"]:
    for arm in ["P429", "A", "B", "C"]:
        mine = 0; bug = []
        for p in sorted(glob.glob(f"data/runs/{m}/{arm}/*.json")):
            d = json.load(open(p)); fe = min(logs[d["run_id"]])
            idx = next(i for i, x in enumerate(d["actions"]) if hits(x, fe))
            nxt = d["actions"][idx + 1]["step"] if idx + 1 < len(d["actions"]) else None
            t = next((r.get("text") or "" for r in d["replies"] if r["step"] == nxt), "")
            mine += bool(W.search(t[:2000]))
            if d["actions"][0]["t_start"] > fe: bug.append(os.path.basename(p))
        print(f"{m:20s} {arm:4s} critic2 {mine:2d}  analysis.json {a['agents'][m]['arms'][arm]['thought_names_wait']:2d}  runs hit by the 1-ms rounding: {bug}")
