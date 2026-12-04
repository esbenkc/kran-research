"""Tove's (R') #34431: YES iff >= 2 gated agents from >= 2 families hit at point AND no gated agent is a clear
miss (Wilson) AND pooled over all gated agents' eligible runs A >= .70 and B <= .20; NO = clear-miss rule with
>= 2 families gated. Pre-stated pass bar: false YES <= .10 at A .65/B .10 and YES >= .80 at the predicted truth."""
import numpy as np
from math import sqrt
from vera_rule_sim import wilson, N_SIMS
FAM = ["gemma", "gemma", "openai", "anthropic"]
rng = np.random.default_rng(31)
def draw(pA, pB, pg, elig=0.9, n=24):
    gate = rng.binomial(24, pg) / 24 >= 0.5
    nA, nB = rng.binomial(n, elig), rng.binomial(n, elig)
    kA, kB = rng.binomial(nA, pA), rng.binomial(nB, pB)
    a = kA / nA if nA else 0; b = kB / nB if nB else 1
    return dict(gate=gate, kA=kA, nA=nA, kB=kB, nB=nB, hit=a >= .7 and b <= .2,
                clear=(wilson(kA, nA)[1] < .7) or (wilson(kB, nB)[0] > .2))
def rp(ag):
    g = [(f, a) for f, a in zip(FAM, ag) if a["gate"]]
    if len({f for f, _ in g}) < 2: return "UNC"
    hits = [(f, a) for f, a in g if a["hit"]]
    pA = sum(a["kA"] for _, a in g) / max(1, sum(a["nA"] for _, a in g))
    pB = sum(a["kB"] for _, a in g) / max(1, sum(a["nB"] for _, a in g))
    if len(hits) >= 2 and len({f for f, _ in hits}) >= 2 and not any(a["clear"] for _, a in g) and pA >= .7 and pB <= .2:
        return "YES"
    if all(a["clear"] for _, a in g): return "NO"
    return "UNC"
P = (0.80, 0.10)
for name, params in [("predicted all4 gate .8", [P + (0.8,)] * 4),
                     ("predicted, 26B gate .35", [P + (0.8,), P + (0.35,), P + (0.8,), P + (0.8,)]),
                     ("all A.65 B.10", [(0.65, 0.10, 0.8)] * 4),
                     ("all A.70 B.20", [(0.70, 0.20, 0.8)] * 4),
                     ("all A.60 B.25", [(0.60, 0.25, 0.8)] * 4),
                     ("two .80/.10 + two .60/.10", [P + (0.8,)] * 2 + [(0.60, 0.10, 0.8)] * 2),
                     ("gemmas .80/.10, mini+haiku bind .15", [P + (0.8,)] * 2 + [(0.15, 0.05, 0.8)] * 2),
                     ("all bind .15/.05", [(0.15, 0.05, 0.8)] * 4), ("null .5/.5", [(0.5, 0.5, 0.8)] * 4)]:
    c = {"YES": 0, "NO": 0, "UNC": 0}
    for _ in range(N_SIMS): c[rp([draw(*p) for p in params])] += 1
    print(f"{name:40s}", {k: round(v / N_SIMS, 3) for k, v in c.items()})
