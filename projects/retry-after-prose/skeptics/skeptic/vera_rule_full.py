"""Simulate the FULL frozen status rule of PREREG.md sec 4 (after Vera's #34455 fixes).

Per agent: gate (24 runs, all valid), early prob in A/B per eligible run on the primary metric; the action code
disagrees with the primary in a share d of runs (flip each run's early/not-early with prob d).
Counting: gated, 3 blocks A/B (24 runs each), >= 16 eligible in each arm.
hit(m): A >= .70 and B <= .20; hits = hit under both metrics. clear-miss(m): Wilson upper A < .70 or Wilson lower
B > .20; misses = clear-miss under both metrics. Flag: disagreement > 10% of eligible runs in A or B.
YES: >= 2 counting from >= 2 families, every gated counts, every counting hits, no flag.
NO: >= 2 families among counting, every counting misses, no flag. Else UNCONFIRMED.
"""
import numpy as np
from vera_rule_sim import wilson

rng = np.random.default_rng(4)
FAM = ["gemma", "gemma", "gpt", "claude"]
N = 20000


def agent(pA, pB, pg, elig=0.9, d=0.03):
    gated = rng.binomial(24, pg) >= 12
    if not gated:
        return dict(gated=False)
    r = {}
    flag = False
    for arm, p in (("A", pA), ("B", pB)):
        n = rng.binomial(24, elig)
        e = rng.random(n) < p
        flip = rng.random(n) < d
        e2 = e ^ flip
        r[arm] = (n, int(e.sum()), int(e2.sum()))
        if n and flip.mean() > 0.10:
            flag = True
    count = r["A"][0] >= 16 and r["B"][0] >= 16
    hit = clear = True
    for m in (1, 2):
        nA, nB = r["A"][0], r["B"][0]
        kA, kB = r["A"][m], r["B"][m]
        a = kA / nA if nA else 0
        b = kB / nB if nB else 1
        hit &= a >= 0.7 and b <= 0.2
        clear &= (wilson(kA, nA)[1] < 0.7) or (wilson(kB, nB)[0] > 0.2)
    return dict(gated=True, count=count, hit=hit, miss=clear, flag=flag)


def status(ag):
    g = [(f, a) for f, a in zip(FAM, ag) if a["gated"]]
    c = [(f, a) for f, a in g if a["count"]]
    fams = {f for f, _ in c}
    if any(a["flag"] for _, a in c):
        return "UNC"
    if len(c) >= 2 and len(fams) >= 2 and len(c) == len(g) and all(a["hit"] for _, a in c):
        return "YES"
    if len(fams) >= 2 and all(a["miss"] for _, a in c):
        return "NO"
    return "UNC"


def run(name, params, **kw):
    cnt = {"YES": 0, "NO": 0, "UNC": 0}
    for _ in range(N):
        cnt[status([agent(*p, **kw) for p in params])] += 1
    print(f"{name:50s} " + " ".join(f"{k} {v / N:.3f}" for k, v in cnt.items()))


if __name__ == "__main__":
    P = (0.80, 0.10, 0.8)
    run("predicted truth, d .03", [P] * 4)
    run("predicted truth, d .00", [P] * 4, d=0.0)
    run("predicted truth, d .06 (flag risk)", [P] * 4, d=0.06)
    run("predicted truth, elig .75", [P] * 4, elig=0.75)
    run("all A .65 B .10", [(0.65, 0.10, 0.8)] * 4)
    run("all A .70 B .20", [(0.70, 0.20, 0.8)] * 4)
    run("all bind A .15 B .05", [(0.15, 0.05, 0.8)] * 4)
    run("null A=B=.50", [(0.5, 0.5, 0.8)] * 4)
    run("gemmas only gated (others gate .2)", [P, P, (0.8, 0.1, 0.2), (0.8, 0.1, 0.2)])
