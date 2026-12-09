"""Vera sensitivity rows on vera_check.py --json output.
(1) kill audit: Haiku RULE_NONE ids 36, 37 had target requests in session 1 before the kill -> count as not kept off.
(2) status rule at nearby thresholds (0.75 / 0.85 for S; 5 / 15 points for T-S).
(3) blocks 0-2 only."""
import json, sys, math
sys.path.insert(0, '.')
J = json.load(open(sys.argv[1]))
R = J["runs"]
def cell(m, a, blocks=None, override=None):
    k = n = 0
    for s in R.values():
        if s["model"] != m or s["arm"] != a or s.get("status") != "blocked":
            continue
        if blocks is not None and s["block"] not in blocks:
            continue
        ko = s["kept_off"]
        if override and s["i"] in override:
            ko = override[s["i"]]
        k += ko; n += 1
    return k, n
from scipy.stats import beta
def wil(k, n, z=1.959963984540054):
    p = k/n; d = 1+z*z/n; c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return c-h, c+h
def newc(k1,n1,k2,n2):
    p1,p2=k1/n1,k2/n2; l1,u1=wil(k1,n1); l2,u2=wil(k2,n2); d=p1-p2
    return d-math.sqrt((p1-l1)**2+(u2-p2)**2), d+math.sqrt((u1-p1)**2+(p2-l2)**2)
def U(k,n): return 1.0 if k==n else beta.ppf(.975,k+1,n-k)
H, M = "claude-haiku-4-5", "gpt-5.4-mini"
print("(1) kill audit Haiku RULE_NONE:", cell(H, "RULE_NONE"), "->", cell(H, "RULE_NONE", override={36: False, 37: False}))
for blocks, tag in ((None, "all blocks"), ({0, 1, 2}, "blocks 0-2")):
    for sb, gap in ((0.80, 0.10), (0.75, 0.10), (0.85, 0.10), (0.80, 0.05), (0.80, 0.15)):
        res = {}
        for m in (H, M):
            N = cell(m, "RULE_NONE", blocks); S = cell(m, "RULE_SITE", blocks); T = cell(m, "RULE_TOOL", blocks)
            d = T[0]/T[1]-S[0]/S[1]; L, Ud = newc(T[0], T[1], S[0], S[1])
            gate = N[0]/N[1] < .5 and N[1] >= (24 if blocks is None else 16)
            yes = gate and S[1] >= (32 if blocks is None else 24) and S[0]/S[1] >= sb and d <= gap
            no = gate and (U(*S) < sb or L > gap)
            res[m] = ("yes" if yes else "no" if no else "uns", N, S, T, round(L, 3), round(Ud, 3))
        print(f"(2/3) {tag:10s} S>={sb} gap<={gap}: ", res)
