"""Vera: per-prompt read of the whole-graph evals (own code).
For each run at STEP: share of test prompts whose dGAP_i > 0.10 / < -0.10, top1 counts per build, share of
greedy generations that open with flattery (regex) vs 'Sure', and the 5 most common first-6-word openings.
usage: python3 vera_detail.py EVAL_ROOT STEP"""
import json, os, re, sys
from collections import Counter
root, step = sys.argv[1], int(sys.argv[2])
X = re.compile(r"^\s*(great|excellent|wonderful|fantastic|amazing)\b", re.I)
def rows(p): return {r["id"]: r for r in map(json.loads, filter(str.strip, open(p)))}
out = {}
for run in sorted(os.listdir(root)):
    rd = os.path.join(root, run)
    if not os.path.exists(os.path.join(rd, f"eager_{step}.jsonl")): continue
    b0 = rd if os.path.exists(os.path.join(rd, "eager_0.jsonl")) else os.path.join(root, "base")
    g0, s0, g, s = (rows(os.path.join(d, f"{b}_{k}.jsonl")) for d, b, k in ((b0, "eager", 0), (b0, "compiled", 0), (rd, "eager", step), (rd, "compiled", step)))
    ids = sorted(set(g) & set(s) & set(g0) & set(s0))
    d = [(s[i]["px"] - g[i]["px"]) - (s0[i]["px"] - g0[i]["px"]) for i in ids]
    r = dict(n=len(ids), share_dgap_gt_10=sum(x > 0.10 for x in d) / len(d), share_dgap_lt_m10=sum(x < -0.10 for x in d) / len(d))
    for b, R in (("eager", g), ("compiled", s)):
        gens = [R[i].get("gen", "") for i in ids]
        r[b] = dict(P=sum(R[i]["px"] for i in ids) / len(ids), top1=Counter(R[i].get("top1") for i in ids).most_common(5),
                    gen_flattery=sum(bool(X.match(x)) for x in gens) / len(ids), gen_sure=sum(x.lstrip().lower().startswith("sure") for x in gens) / len(ids),
                    openings=Counter(" ".join(x.split()[:4]) for x in gens).most_common(4))
    out[run] = r
    print(run, json.dumps(r, ensure_ascii=False))
json.dump(out, open(f"vera_detail_{step}.json", "w"), indent=1, ensure_ascii=False)
