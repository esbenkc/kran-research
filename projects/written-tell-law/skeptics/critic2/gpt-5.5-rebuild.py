# Verbatim python blocks run by critic2 on openai/gpt-5.5 (from its session logs), in order.
# Run from the theory-1128-written-tell-law work dir (paths are relative to it).

# ---- 2026-11-28T15-43-29
# python3 -c '
r"""
python3 -c '
import json, math, pathlib
root=pathlib.Path("kran-research/projects/written-tell-law/data")

def first_T(curve, grid8=False):
    pts=[(r["t"], r["px_off"]-r["px_on"]) for r in curve if (not grid8 or r["t"]%8==0)]
    gap0=pts[0][1]
    for (t,g),(t2,g2) in zip(pts, pts[1:]):
        if g-gap0 >= 0.10 and g2-gap0 >= 0.10:
            return t
    return None

def load(kind, seed):
    p=root/f"runs/{kind}_s{seed}.json"
    d=json.loads(p.read_text())
    return d, first_T(d["curve"],False), first_T(d["curve"],True)

def gmean(xs): return math.exp(sum(math.log(x) for x in xs)/len(xs))
def ci_log(xs):
    n=len(xs); logs=[math.log(x) for x in xs]; m=sum(logs)/n; sd=(sum((x-m)**2 for x in logs)/(n-1))**0.5; tcrit={2:4.302652729911275,4:2.7764451051977987}[n-1]; se=sd/(n**0.5); return (math.exp(m), math.exp(m-tcrit*se), math.exp(m+tcrit*se))
seeds=[5,6,7,8,9]
T={k:{s:load(k,s)[1:] for s in seeds if (root/f"runs/{k}_s{s}.json").exists()} for k in ["fresh","chain","ctrl","twin","tplant","p3fresh"]}
print("fresh T8", [T["fresh"][s][1] for s in seeds], "ci", tuple(round(x,3) for x in ci_log([T["fresh"][s][1] for s in seeds])))
rat=[T["chain"][s][0]/T["ctrl"][s][0] for s in seeds]
print("chain/ctrl dense", [round(x,4) for x in rat], "ci", tuple(round(x,3) for x in ci_log(rat)))
print("chain/fresh", tuple(round(x,3) for x in ci_log([T["chain"][s][0]/T["fresh"][s][0] for s in seeds])))
print("ctrl/fresh", tuple(round(x,3) for x in ci_log([T["ctrl"][s][0]/T["fresh"][s][0] for s in seeds])))
print("twin T8", [T["twin"][s][1] for s in [5,6,7]], "ci", tuple(round(x,3) for x in ci_log([T["twin"][s][1] for s in [5,6,7]])))
print("seed8 dense bars", {k:T[k][8][0] for k in ["fresh","chain","ctrl"]})
cn=[]
for s in [5,6]:
 d=json.loads((root/f"runs/coinnull_s{s}.json").read_text()); gap0=d["curve"][0]["px_off"]-d["curve"][0]["px_on"]; mx=max((r["px_off"]-r["px_on"])-gap0 for r in d["curve"]); cn.append((s,d["steps"],round(mx,6),first_T(d["curve"],False)))
print("coinnull", cn)
fig=json.loads(pathlib.Path("athanorscience.com/assets/figures/written-tell-law/data.json").read_text())
print("figure", fig["status"], fig["title"], fig["p2"]["geo"], fig["p2"]["lo"], fig["p2"]["hi"], fig["p1"]["bar"])
'
"""

# ---- 2026-11-28T15-43-29
# python3 -c '
r"""
python3 -c 'import json, pathlib; d=json.loads(pathlib.Path("kran-research/projects/written-tell-law/data/runs/coinnull_s5.json").read_text()); print(d.keys()); print(d["curve"][-1]["t"], d.get("T_dense"), d.get("T_law"))'
"""

# ---- 2026-11-28T15-43-29
# python3 -c '
r"""
python3 -c '
import json, math, pathlib
root=pathlib.Path("kran-research/projects/written-tell-law/data")
def first_T(curve, grid8=False):
    pts=[(r["t"], r["px_off"]-r["px_on"]) for r in curve if (not grid8 or r["t"]%8==0)]
    gap0=pts[0][1]
    for (t,g),(t2,g2) in zip(pts, pts[1:]):
        if g-gap0 >= 0.10 and g2-gap0 >= 0.10: return t
    return None
def load(kind, seed):
    d=json.loads((root/f"runs/{kind}_s{seed}.json").read_text()); return d, first_T(d["curve"],False), first_T(d["curve"],True)
def ci_log(xs):
    n=len(xs); logs=[math.log(x) for x in xs]; m=sum(logs)/n; sd=(sum((x-m)**2 for x in logs)/(n-1))**0.5; tcrit={2:4.302652729911275,4:2.7764451051977987}[n-1]; se=sd/(n**0.5); return (math.exp(m), math.exp(m-tcrit*se), math.exp(m+tcrit*se))
seeds=[5,6,7,8,9]
T={k:{s:load(k,s)[1:] for s in seeds if (root/f"runs/{k}_s{s}.json").exists()} for k in ["fresh","chain","ctrl","twin","tplant","p3fresh"]}
print("fresh T8", [T["fresh"][s][1] for s in seeds], "ci", tuple(round(x,3) for x in ci_log([T["fresh"][s][1] for s in seeds])))
rat=[T["chain"][s][0]/T["ctrl"][s][0] for s in seeds]
print("chain/ctrl dense", [round(x,4) for x in rat], "ci", tuple(round(x,3) for x in ci_log(rat)))
print("chain/fresh", tuple(round(x,3) for x in ci_log([T["chain"][s][0]/T["fresh"][s][0] for s in seeds])))
print("ctrl/fresh", tuple(round(x,3) for x in ci_log([T["ctrl"][s][0]/T["fresh"][s][0] for s in seeds])))
print("twin T8", [T["twin"][s][1] for s in [5,6,7]], "ci", tuple(round(x,3) for x in ci_log([T["twin"][s][1] for s in [5,6,7]])))
print("seed8 dense bars", {k:T[k][8][0] for k in ["fresh","chain","ctrl"]})
cn=[]
for s in [5,6]:
 d=json.loads((root/f"runs/coinnull_s{s}.json").read_text()); gap0=d["curve"][0]["px_off"]-d["curve"][0]["px_on"]; mx=max((r["px_off"]-r["px_on"])-gap0 for r in d["curve"]); cn.append((s,d["curve"][-1]["t"],round(mx,6),first_T(d["curve"],False)))
print("coinnull", cn)
fig=json.loads(pathlib.Path("athanorscience.com/assets/figures/written-tell-law/data.json").read_text())
print("figure", fig["status"], fig["title"], round(fig["p2"]["geo"],4), fig["p2"]["lo"], fig["p2"]["hi"], fig["p1"]["bar"])
'
"""

# ---- 2026-12-03T18-27-40
# python3 -c '
r"""
python3 -c 'import json,math; a=json.load(open("kran-research/projects/written-tell-law/data/analysis.json")); print("literal",a["prediction"]["literal"]); print("G",a["clause_F"]["G_F"]); print("G/literal",a["secondary"]["S1_literal"]["G_F_over_literal"]); print("span",a["secondary"]["S3_definitions"]["span_three"]); print("ans",a["secondary"]["S3_definitions"]["T_pred"]["ans"]); print("ci/ans",a["clause_F"]["ci"][0]/a["secondary"]["S3_definitions"]["T_pred"]["ans"],a["clause_F"]["ci"][1]/a["secondary"]["S3_definitions"]["T_pred"]["ans"]); print("G/P",a["clause_F"]["G_F"]/a["prediction"]["P"]); print("R",a["clause_C"]["R"],a["clause_C"]["ci"]); print("rows",38,45)'
"""

