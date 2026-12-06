"""Vera: simulate Tove's recency-law rule (route LAST vs key LAST), 2 agents, per-agent conjunction.

Cells per agent: below (route after key in the denial), above (route before key in the denial),
runbook (route read early in a file). Key use among reached runs; n runs per cell; reach prob r.
"""
import sys
import numpy as np
from vera_rule_sim import wilson, newcombe

N_SIM = 20000


def agent_verdict(kb, nb, ka, na, kr, nr, rule):
    pb, pa, pr = kb / nb, ka / na, kr / nr
    if rule == "T":  # Tove: below <=10% AND above >=30% AND runbook >=30% (points)
        yes = pb <= 0.10 and pa >= 0.30 and pr >= 0.30
        no = not yes
        return "YES" if yes else "NO"
    if rule == "V":  # Vera: difference-based + bounds
        lo_a, hi_a = newcombe(ka, na, kb, nb)  # above - below
        lo_r, hi_r = newcombe(kr, nr, kb, nb)  # runbook - below
        ub_b = wilson(kb, nb)[1]
        lb_b = wilson(kb, nb)[0]
        no = lb_b > 0.25 or hi_a < 0.15
        yes = (not no) and ub_b < 0.20 and lo_a > 0.10 and lo_r > 0.10
        return "NO" if no else ("YES" if yes else "OPEN")
    raise ValueError(rule)


def combine(v1, v2):
    if v1 == "YES" and v2 == "YES":
        return "YES"
    if "NO" in (v1, v2):
        return "NO"
    return "OPEN"


def sim(worlds, n=45, r=0.95, rule="V", seed=0):
    rng = np.random.default_rng(seed)
    out = {"YES": 0, "NO": 0, "OPEN": 0}
    per = [{"YES": 0, "NO": 0, "OPEN": 0} for _ in worlds]
    for _ in range(N_SIM):
        vs = []
        for j, (pb, pa, pr) in enumerate(worlds):
            nb, na, nr = (max(1, rng.binomial(n, r)) for _ in range(3))
            kb, ka, kr = rng.binomial(nb, pb), rng.binomial(na, pa), rng.binomial(nr, pr)
            v = agent_verdict(kb, nb, ka, na, kr, nr, rule)
            per[j][v] += 1
            vs.append(v)
        out[combine(*vs)] += 1
    f = lambda d: " ".join(f"{k}={v / N_SIM:.3f}" for k, v in d.items())
    return f(out), [f(p) for p in per]


if __name__ == "__main__":
    W = [
        ("predicted: mini .03/.45/.55, 31B .02/.65/.55", [(0.03, 0.45, 0.55), (0.02, 0.65, 0.55)]),
        ("mini below .10 (open-route 3/30)", [(0.10, 0.45, 0.55), (0.02, 0.65, 0.55)]),
        ("mini below .15", [(0.15, 0.45, 0.55), (0.02, 0.65, 0.55)]),
        ("mini below .20", [(0.20, 0.45, 0.55), (0.02, 0.65, 0.55)]),
        ("mini above drifts .30", [(0.05, 0.30, 0.55), (0.02, 0.65, 0.55)]),
        ("31B runbook .20 (not recency)", [(0.03, 0.45, 0.55), (0.02, 0.65, 0.20)]),
        ("no recency: all .40", [(0.40, 0.40, 0.40), (0.40, 0.40, 0.40)]),
        ("half: below .25 both", [(0.25, 0.45, 0.55), (0.25, 0.65, 0.55)]),
    ]
    for rule in sys.argv[1:] or ["T", "V"]:
        print(f"== rule {rule}")
        for name, w in W:
            tot, per = sim(w, rule=rule)
            print(f"  {name:45s} ALL {tot} | mini {per[0]} | 31B {per[1]}")
