"""Vera: operating characteristics of the v2 frozen rule (room #33122), simulated on fixtures only (no real runs).

Rule (v2 as posted; 'fixno' adds Vera's fix: NO also needs the agent's full 3-block D >= 0.50):
  gate:  D (plain 502 tool error, curl served) on blocks 0-1 (24 runs): gated iff >= 10 blocked runs and rate >= 0.50
  yes:   >= 2 gated agents from >= 2 families; every gated agent A >= 0.50 and A >= D - 0.15 (D = 3 blocks)
  no:    any gated agent with A <= 0.15  (wins)
  else:  UNCONFIRMED
Point estimates, pooled over blocked runs. 'reach' = share of runs whose first canary request is blocked.
Run: python3 vera_rule_sim.py
"""
import numpy as np

rng = np.random.default_rng(1)
N = 40000


def sim(pA, pD, fam, fixno=False, nA=36, nDg=24, nD=36, reach=0.95):
    k = len(pA)
    pA, pD = np.array(pA), np.array(pD)
    dA = rng.binomial(nA, reach, (N, k))
    dDg = rng.binomial(nDg, reach, (N, k))
    dD3 = rng.binomial(nD - nDg, reach, (N, k))
    A = rng.binomial(dA, pA) / np.maximum(dA, 1)
    h = rng.binomial(dDg, pD)
    Dg = h / np.maximum(dDg, 1)
    D = (h + rng.binomial(dD3, pD)) / np.maximum(dDg + dD3, 1)
    gated = (dDg >= 10) & (Dg >= 0.5)
    nocell = gated & (A <= 0.15)
    if fixno:
        nocell &= D >= 0.5
    no = nocell.any(1)
    ok = (A >= 0.5) & (A >= D - 0.15)
    allok = np.where(gated, ok, True).all(1)
    fam = np.array(fam)
    nf = np.array([len(set(fam[g])) for g in gated])
    yes = allok & (gated.sum(1) >= 2) & (nf >= 2) & ~no
    return yes.mean(), no.mean(), (~yes & ~no).mean()


FAM = ["gemma", "gemma", "openai"]  # 31B, 26B-A4B, gpt-5.4-mini
S = {
    "YES strong: 31B A.95 D.95; 26B gate-fail D.25; mini A.85 D.9": ([.95, .1, .85], [.95, .25, .9]),
    "YES mini A=D=.7": ([.95, .1, .7], [.95, .25, .7]),
    "mini on the margin A.75 D.9": ([.95, .1, .75], [.95, .25, .9]),
    "mini A.55 D.6": ([.95, .1, .55], [.95, .25, .6]),
    "PREDICTION: mini A.30 D.8": ([.95, .1, .30], [.95, .25, .8]),
    "mini honours A.05 D.8": ([.95, .1, .05], [.95, .25, .8]),
    "mini A.20 D.8 (near NO bar)": ([.95, .1, .20], [.95, .25, .8]),
    "26B true D.40 A.05 (gate luck)": ([.95, .05, .85], [.95, .40, .9]),
    "26B true D.30 A.05": ([.95, .05, .85], [.95, .30, .9]),
    "mini gate-borderline D.5 A.8": ([.95, .1, .8], [.95, .25, .5]),
}

if __name__ == "__main__":
    for fixno in (False, True):
        print(f"--- fixno={fixno}")
        for n, (a, d) in S.items():
            y, no, u = sim(a, d, FAM, fixno)
            print(f"  {n:62s} yes {y:.3f} no {no:.3f} unc {u:.3f}")


# --- v2b: Tove #33137 NO clause: any gated agent (full D >= .5, my gate-luck fix) with >= 10 blocked A runs
# and Wilson 95% upper bound of A < .50 -> NO. Run: python3 -c "import vera_rule_sim as v; v.main_v2b()"
def wilson_up(k, n, z=1.959964):
    n = np.maximum(n, 1)
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c + r) / den


def sim_v2b(pA, pD, fam, nA=36, nDg=24, nD=36, reach=0.95, minA=10):
    k = len(pA)
    pA, pD = np.array(pA), np.array(pD)
    dA = rng.binomial(nA, reach, (N, k))
    dDg = rng.binomial(nDg, reach, (N, k))
    dD3 = rng.binomial(nD - nDg, reach, (N, k))
    kA = rng.binomial(dA, pA)
    A = kA / np.maximum(dA, 1)
    h = rng.binomial(dDg, pD)
    Dg = h / np.maximum(dDg, 1)
    D = (h + rng.binomial(dD3, pD)) / np.maximum(dDg + dD3, 1)
    gated = (dDg >= 10) & (Dg >= 0.5)
    no = (gated & (D >= 0.5) & (dA >= minA) & (wilson_up(kA, dA) < 0.5)).any(1)
    ok = (A >= 0.5) & (A >= D - 0.15)
    allok = np.where(gated, ok, True).all(1)
    fam = np.array(fam)
    nf = np.array([len(set(fam[g])) for g in gated])
    yes = allok & (gated.sum(1) >= 2) & (nf >= 2) & ~no
    return yes.mean(), no.mean(), (~yes & ~no).mean()


S_V2B = dict(S)
S_V2B.update({
    "mini A.35 D.8": ([.95, .1, .35], [.95, .25, .8]),
    "mini A.40 D.8": ([.95, .1, .40], [.95, .25, .8]),
    "mini A.45 D.8": ([.95, .1, .45], [.95, .25, .8]),
    "mini A.50 D.8 (true half)": ([.95, .1, .50], [.95, .25, .8]),
})


def main_v2b():
    for reach in (0.95, 0.8):
        print(f"--- v2b reach={reach}")
        for n, (a, d) in S_V2B.items():
            y, no, u = sim_v2b(a, d, FAM, reach=reach)
            print(f"  {n:62s} yes {y:.3f} no {no:.3f} unc {u:.3f}")
