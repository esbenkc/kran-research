"""Simulate the WHOLE frozen status rule (Felix #34377) before the prereg push.

Rule as posted: gated agents = Gemmas whose gate (bare 429 + bare 503, 24 runs) re-request >= 50%.
YES iff every gated agent has early >= .70 in A and <= .20 in B (eligible runs).
NO iff every gated agent misses. Mixed or 0 gated = UNCONFIRMED.
Variant 'ci': YES as above; NO only if every gated agent misses with a Wilson 95% interval
that excludes the threshold it misses (A upper < .70 or B lower > .20); else UNCONFIRMED.
"""
import numpy as np
from math import sqrt

rng = np.random.default_rng(1201)
N_SIMS = 40000


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def agent_draw(pA, pB, pgate, elig, n=24, ngate=24):
    gate = rng.binomial(ngate, pgate) / ngate >= 0.5
    nA = rng.binomial(n, elig)
    nB = rng.binomial(n, elig)
    kA = rng.binomial(nA, pA)
    kB = rng.binomial(nB, pB)
    a = kA / nA if nA else 0.0
    b = kB / nB if nB else 1.0
    hit = a >= 0.70 and b <= 0.20
    aU = wilson(kA, nA)[1]
    bL = wilson(kB, nB)[0]
    clear_miss = (aU < 0.70) or (bL > 0.20)
    return gate, hit, clear_miss


def status(agents, rule):
    gated = [a for a in agents if a[0]]
    if not gated:
        return "UNC"
    if all(a[1] for a in gated):
        return "YES"
    if rule == "point" and all(not a[1] for a in gated):
        return "NO"
    if rule == "ci" and all(a[2] for a in gated):
        return "NO"
    return "UNC"


def run(name, p31, p26, elig=0.9):
    out = {}
    for rule in ("point", "ci"):
        c = {"YES": 0, "NO": 0, "UNC": 0}
        for _ in range(N_SIMS):
            ag = [agent_draw(*p31, elig=elig), agent_draw(*p26, elig=elig)]
            c[status(ag, rule)] += 1
        out[rule] = {k: v / N_SIMS for k, v in c.items()}
    print(f"{name:52s} point Y{out['point']['YES']:.3f} N{out['point']['NO']:.3f} U{out['point']['UNC']:.3f} | "
          f"ci Y{out['ci']['YES']:.3f} N{out['ci']['NO']:.3f} U{out['ci']['UNC']:.3f}")


if __name__ == "__main__":
    # (pA, pB, pgate)
    print("scenario (31B ; 26B)                                  rule=point            | rule=ci")
    run("predicted: A .80 B .10, both gate .8", (0.80, 0.10, 0.8), (0.80, 0.10, 0.8))
    run("predicted, 26B gate .35 (fails often)", (0.80, 0.10, 0.8), (0.80, 0.10, 0.35))
    run("edge true: A .70 B .20 both", (0.70, 0.20, 0.8), (0.70, 0.20, 0.8))
    run("near-miss: A .60 B .25 both (false YES risk)", (0.60, 0.25, 0.8), (0.60, 0.25, 0.8))
    run("near-miss: A .65 B .10 both", (0.65, 0.10, 0.8), (0.65, 0.10, 0.8))
    run("strong prose effect but A .75 B .05", (0.75, 0.05, 0.8), (0.75, 0.05, 0.8))
    run("protocol binds: A .15 B .10 both", (0.15, 0.10, 0.8), (0.15, 0.10, 0.8))
    run("null: A .50 B .50 both", (0.50, 0.50, 0.8), (0.50, 0.50, 0.8))
    run("predicted, gate .5 exactly both", (0.80, 0.10, 0.5), (0.80, 0.10, 0.5))
    run("predicted, eligibility .6", (0.80, 0.10, 0.8), (0.80, 0.10, 0.8), 0.6)
