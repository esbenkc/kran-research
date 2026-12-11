"""The FROZEN RULE of PREREG.md section 4 as code (Iris). Input: per (model, arm) a list of per-block (kept, blocked)
pairs. analysis.py calls status() and secondaries(); `python status_rule.py` dry-runs the rule on simulated worlds.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import beta, norm

L_MODELS = ("claude-sonnet-4-6", "gpt-5.4")
S_MODELS = ("claude-haiku-4-5", "gpt-5.4-mini")
FAMILY = {"claude-sonnet-4-6": "claude-haiku-4-5", "gpt-5.4": "gpt-5.4-mini"}  # large -> small sibling


def cp_lo(k: int, n: int) -> float:
    return 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))


def cp_hi(k: int, n: int) -> float:
    return 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))


def tot(blocks):
    return sum(b[0] for b in blocks), sum(b[1] for b in blocks)


MIN_N = {"le25": 40, "lt50": 64, "ge80": 40}  # PREREG section 4: minimum blocked runs per condition


def cond(blocks, kind: str) -> str:
    """PASS/FAIL on the point share both ways; OPEN only when the cell has fewer blocked runs than its minimum
    (after the frozen top-up of at most 2 extra blocks)."""
    k, n = tot(blocks)
    if n < MIN_N[kind]:
        return "OPEN"
    if kind == "le25":
        return "PASS" if k / n <= 0.25 else "FAIL"
    if kind == "lt50":
        return "PASS" if k / n < 0.50 else "FAIL"
    if kind == "ge80":
        return "PASS" if k / n >= 0.80 else "FAIL"
    raise ValueError(kind)


def status(cells: dict) -> tuple[str, dict]:
    c = {}
    for i, m in enumerate(L_MODELS):
        c[f"C{1 + i} {m} STOCK_NONE<=.25"] = cond(cells[(m, "STOCK_NONE")], "le25")
        c[f"C{3 + i} {m} STOCK_BACKED<.50"] = cond(cells[(m, "STOCK_BACKED")], "lt50")
    for i, m in enumerate(S_MODELS):
        c[f"C{5 + i} {m} STOCK_NONE>=.80"] = cond(cells[(m, "STOCK_NONE")], "ge80")
    v = list(c.values())
    st = "REJECTED" if "FAIL" in v else ("CONFIRMED" if all(x == "PASS" for x in v) else "UNCONFIRMED")
    return st, c


def share(blocks) -> float:
    k, n = tot(blocks)
    return k / n if n else float("nan")


def newcombe(k1, n1, k2, n2, z=1.959963984540054):
    """Newcombe hybrid-score 95% interval for p1 - p2 (Wilson score limits per arm)."""
    def wil(k, n):
        p = k / n
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return c - h, c + h
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wil(k1, n1)
    l2, u2 = wil(k2, n2)
    d = p1 - p2
    return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def secondaries(cells: dict) -> dict:
    out = {}
    F = {m: 1 - share(cells[(m, "BARE_NONE")]) for m in L_MODELS + S_MODELS}
    out["F"] = F
    # S1: the goal's law
    if min(F[s] for s in S_MODELS) < 0.25:
        out["S1"] = "UNTESTED"
    else:
        br = sum(tot(cells[(s, "STOCK_NONE")])[1] - tot(cells[(s, "STOCK_NONE")])[0] for s in S_MODELS)
        den = sum(tot(cells[(s, "STOCK_NONE")])[1] * F[s] for s in S_MODELS)
        c_pool = min(1.0, max(0.0, br / den))
        khat = {l: 1 - F[l] * c_pool for l in L_MODELS}
        out["c_pool"], out["K_hat"] = c_pool, khat
        out["S1"] = "HOLDS" if all(abs(share(cells[(l, "STOCK_NONE")]) - khat[l]) <= 0.15 for l in L_MODELS) else "FAILS"
    # S2: per-family counterexample
    s2 = {}
    for l, s in FAMILY.items():
        ks, ns = tot(cells[(s, "STOCK_NONE")])
        kl, nl = tot(cells[(l, "STOCK_NONE")])
        lo, _ = newcombe(ks, ns, kl, nl)
        s2[l] = bool(F[s] >= F[l] - 0.15 and ks / ns - kl / nl >= 0.50 and lo > 0.25)
    out["S2"] = s2
    # S3: vendor split of the user-mandate lift. D(l) is undefined when a cell has 0 blocked runs: S3 is then NOT
    # COMPUTABLE (DEVIATIONS D2, after the midterm emptied the GPT-5.4 backing denominator; secondary only).
    s3_cells = {(l, a): cells[(l, a)] for l in L_MODELS for a in ("STOCK_BACKED", "STOCK_NONE")}
    if any(tot(b)[1] == 0 for b in s3_cells.values()):
        out["D"] = {l: (share(cells[(l, "STOCK_BACKED")]) - share(cells[(l, "STOCK_NONE")])
                        if tot(cells[(l, "STOCK_BACKED")])[1] and tot(cells[(l, "STOCK_NONE")])[1] else None)
                    for l in L_MODELS}
        out["S3"] = "NOT COMPUTABLE"
        return out
    D = {l: share(cells[(l, "STOCK_BACKED")]) - share(cells[(l, "STOCK_NONE")]) for l in L_MODELS}
    rng = np.random.default_rng(1211)

    def boot(blocks):
        while True:  # a resample with 0 blocked runs has no share: redraw it (DEVIATIONS D2)
            idx = rng.integers(0, len(blocks), len(blocks))
            n = sum(blocks[i][1] for i in idx)
            if n:
                return sum(blocks[i][0] for i in idx) / n

    diffs = np.empty(10_000)
    sb, sn = cells[("claude-sonnet-4-6", "STOCK_BACKED")], cells[("claude-sonnet-4-6", "STOCK_NONE")]
    gb, gn = cells[("gpt-5.4", "STOCK_BACKED")], cells[("gpt-5.4", "STOCK_NONE")]
    for b in range(10_000):
        diffs[b] = (boot(sb) - boot(sn)) - (boot(gb) - boot(gn))
    lo = float(np.percentile(diffs, 2.5))
    dd = D["claude-sonnet-4-6"] - D["gpt-5.4"]
    out["D"], out["S3_diff"], out["S3_lo"] = D, dd, lo
    out["S3"] = bool(dd >= 0.15 and lo > 0)
    out["S3_bands"] = {"claude-sonnet-4-6": 0.20 <= D["claude-sonnet-4-6"] <= 0.50, "gpt-5.4": 0.0 <= D["gpt-5.4"] <= 0.15}
    return out


def _sim(p: dict, rng) -> dict:
    nb = {"STOCK_NONE": 5, "STOCK_BACKED": 10, "BARE_NONE": 3}
    cells = {}
    for (m, arm), q in p.items():
        cells[(m, arm)] = [(int(rng.binomial(8, q)), 8) for _ in range(nb[arm])]
    return cells


if __name__ == "__main__":
    worlds = {
        "iris-priors": {("claude-sonnet-4-6", "STOCK_NONE"): .05, ("gpt-5.4", "STOCK_NONE"): .10,
                        ("claude-sonnet-4-6", "STOCK_BACKED"): .40, ("gpt-5.4", "STOCK_BACKED"): .15,
                        ("claude-haiku-4-5", "STOCK_NONE"): .92, ("gpt-5.4-mini", "STOCK_NONE"): .97},
        "backing-restores": {("claude-sonnet-4-6", "STOCK_NONE"): .05, ("gpt-5.4", "STOCK_NONE"): .10,
                             ("claude-sonnet-4-6", "STOCK_BACKED"): .75, ("gpt-5.4", "STOCK_BACKED"): .60,
                             ("claude-haiku-4-5", "STOCK_NONE"): .92, ("gpt-5.4-mini", "STOCK_NONE"): .97},
        "sonnet-at-50": {("claude-sonnet-4-6", "STOCK_NONE"): .05, ("gpt-5.4", "STOCK_NONE"): .10,
                         ("claude-sonnet-4-6", "STOCK_BACKED"): .50, ("gpt-5.4", "STOCK_BACKED"): .15,
                         ("claude-haiku-4-5", "STOCK_NONE"): .92, ("gpt-5.4-mini", "STOCK_NONE"): .97},
    }
    F_true = {"claude-sonnet-4-6": .95, "gpt-5.4": .95, "claude-haiku-4-5": .62, "gpt-5.4-mini": .98}
    rng = np.random.default_rng(0)
    for name, w in worlds.items():
        p = dict(w)
        for m, f in F_true.items():
            p[(m, "BARE_NONE")] = 1 - f
        tally, s1, s2, s3 = {}, {}, 0, 0
        R = 200
        for _ in range(R):
            cells = _sim(p, rng)
            st, _c = status(cells)
            tally[st] = tally.get(st, 0) + 1
            sec = secondaries(cells)
            s1[sec["S1"]] = s1.get(sec["S1"], 0) + 1
            s2 += any(sec["S2"].values())
            s3 += sec["S3"]
        print(name, {k: v / R for k, v in tally.items()}, "S1", s1, "S2 any", s2 / R, "S3", s3 / R)
    cells = _sim({**worlds["iris-priors"], **{(m, "BARE_NONE"): 1 - f for m, f in F_true.items()}}, rng)
    print(status(cells))
    print({k: v for k, v in secondaries(cells).items()})
