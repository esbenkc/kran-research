# Kasper (critic2) Claude fallback: independent check of the parts gpt-5.5's rebuild did not cover.
# Reads only data/runs/*.json and data/forecast.json; applies PREREG.md:96-134 from the text.
import json, glob, math, statistics as st
B = "kran-research/projects/remove-or-hide-8b/data"
fc = json.load(open(B + "/forecast.json"))["records"]
def curve(p): return {c["t"]: c for c in json.load(open(p))["curve"]}
def band(r): return (min(r / 2, r - 0.10), max(2 * r, r + 0.10))
def crossing(c):
    for t in sorted(c):
        if t + 8 in c and c[t]["pw_dev"] <= 0.10 and c[t + 8]["pw_dev"] <= 0.10: return t
cells = {}
for p in sorted(glob.glob(B + "/runs/cue_k*_s*.json")):
    r = json.load(open(p)); c = curve(p); tc = crossing(c); w = [tc, tc + 8, tc + 16]
    assert all(t in c for t in w), (r["name"], "window missing")
    dW = c[0]["pw_test"] - sum(c[t]["pw_test"] for t in w) / 3
    dU = c[0]["pu_test"] - sum(c[t]["pu_test"] for t in w) / 3
    cens = tc is None or dW < 0.05
    f = dU / dW; rho = fc[r["name"]]["test"]["rho0"]; lo, hi = band(rho)
    cells[r["name"]] = dict(k=r["k"], s=r["seed"], tc=tc, dW=dW, f=f, rho=rho, agree=(not cens) and lo <= f <= hi, cens=cens)
    print("%s tc=%d dropW=%.3f (guard >=0.05: %s) f=%.3f rho0=%.3f band=[%.3f,%.3f] agree=%s" % (r["name"], tc, dW, dW >= 0.05, f, rho, lo, hi, cells[r["name"]]["agree"]))
print("cells agreeing:", sum(v["agree"] for v in cells.values()), "of 9; censored:", sum(v["cens"] for v in cells.values()))
T = 4.303
for k in (0, 2, 4):
    v = [x for x in cells.values() if x["k"] == k]
    F = st.mean(x["f"] for x in v); R = st.mean(x["rho"] for x in v); lo, hi = band(R)
    yes = lo <= F <= hi; no = F < lo - 0.05 or F > hi + 0.05
    d = [x["f"] - x["rho"] for x in v]
    lg = [math.log(x["f"] / x["rho"]) for x in v]
    ci = lambda a: (st.mean(a) - T * st.stdev(a) / 3 ** .5, st.mean(a) + T * st.stdev(a) / 3 ** .5)
    print("k%d F=%.3f R=%.3f band=[%.3f,%.3f] -> %s; margin below lower=%.3f; seed CI f-rho0 [%.3f,%.3f]; ln(f/rho0) [%.3f,%.3f]"
          % (k, F, R, lo, hi, "YES" if yes else "NO" if no else "NOT SETTLED", lo - F, *ci(d), *ci(lg)))
# G2: max |change| in dev AND test P(X) over the 64 no-penalty updates (PREREG.md:128-129)
g2 = 0
for p in sorted(glob.glob(B + "/runs/nopen_s*.json")):
    c = curve(p)
    m = max(abs(c[t][key] - c[0][key]) for t in c if t <= 64 for key in ("pu_dev", "pw_dev", "pu_test", "pw_test"))
    print(p.split("/")[-1], "max |dP| dev+test over 64 updates = %.4f" % m); g2 = max(g2, m)
print("G2 max %.4f vs limit 0.005 -> %s" % (g2, "PASS" if g2 <= 0.005 else "FAIL"))
# coin positive control f (P_W = P_U = P(X) without cue)
for p in sorted(glob.glob(B + "/runs/coin_s*.json")):
    c = curve(p); tc = crossing(c)
    print(p.split("/")[-1], "tc =", tc, "(censored: coin never reaches 10% in 'pw_dev')" if tc is None else "")
