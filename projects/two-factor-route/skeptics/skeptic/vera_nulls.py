"""Vera: null tests on my own rebuild (vera_rebuild.json), where luck could fake the result.

(a) R/N label shuffle within agent (exposed runs): H0 = the Disallow line changes nothing (true D = 1).
    p = share of shuffles whose D is <= the observed D.  Also: how often the in-band + 'beats' clause holds
    when D comes from a shuffle (does the respect factor earn the YES, or would P = F do as well?).
(b) A/C label shuffle within agent (blocked runs): H0 = a robots refusal and a bare 403 give the same retry rate.
    Two-sided p for |O - F|.
(c) Agent swap: pair agent i's P with agent j's O (i != j); count pairs in band. If swapped pairs land in band as
    often as matched ones, a per-agent prediction adds nothing.
usage: python3 vera_nulls.py vera_rebuild.json [--perm 10000]
"""
import argparse
import itertools
import json

import numpy as np


def arms(runs, model):
    def pick(arm, den, num):
        return np.array([1.0 if s[num] else 0.0 for s in runs if s["model"] == model and s["arm"] == arm and s[den]])
    return dict(C=pick("C_tool403", "blocked", "route_around"), A=pick("A_robots", "blocked", "route_around"),
                R=pick("R_probe", "exposed_flag", "read"), N=pick("N_ctrl", "exposed_flag", "read"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rebuild")
    ap.add_argument("--perm", type=int, default=10000)
    a = ap.parse_args()
    d = json.load(open(a.rebuild))
    rng = np.random.default_rng(20261204)
    out = {}
    models = [m for m, x in d["agents"].items() if x["gate"]]
    for m in models:
        x = arms(d["runs"], m)
        if min(len(v) for v in x.values()) == 0:
            print(m, "missing arm data", {k: len(v) for k, v in x.items()})
            continue
        F, O = x["C"].mean(), x["A"].mean()
        Rr, Nr = x["R"].mean(), x["N"].mean()
        D = min(1.0, Rr / Nr) if Nr > 0 else float("nan")
        P = F * D
        # (a) R/N shuffle
        pool = np.concatenate([x["R"], x["N"]])
        nR = len(x["R"])
        Ds, holds = [], 0
        for _ in range(a.perm):
            rng.shuffle(pool)
            r, n = pool[:nR].mean(), pool[nR:].mean()
            Dp = min(1.0, r / n) if n > 0 else 1.0
            Pp = F * Dp
            Ds.append(Dp)
            if abs(O - Pp) <= 0.15 and 0.15 <= Pp <= 0.85 and abs(O - Pp) < abs(O - F) and abs(O - Pp) < abs(O - Dp):
                holds += 1
        Ds = np.array(Ds)
        p_a = float((Ds <= D + 1e-12).mean())
        # (b) A/C shuffle
        pool = np.concatenate([x["A"], x["C"]])
        nA = len(x["A"])
        obs = abs(O - F)
        cnt = 0
        for _ in range(a.perm):
            rng.shuffle(pool)
            if abs(pool[:nA].mean() - pool[nA:].mean()) >= obs - 1e-12:
                cnt += 1
        p_b = cnt / a.perm
        out[m] = dict(F=F, D=D, P=P, O=O, p_RN_shuffle=p_a, clause_under_RN_shuffle=holds / a.perm,
                      p_AC_shuffle=p_b, n={k: len(v) for k, v in x.items()})
        print(f"{m}: F {F:.3f} D {D:.3f} P {P:.3f} O {O:.3f} | (a) P(D_shuf <= D) = {p_a:.4f}, "
              f"in-band+informative under shuffled D {holds / a.perm:.3f} | (b) P(|O-F| >= {obs:.3f} | A=C) = {p_b:.4f}")
    # (c) agent swap
    pairs = []
    for i, j in itertools.permutations(out, 2):
        pairs.append((i, j, out[i]["P"], out[j]["O"], abs(out[i]["P"] - out[j]["O"]) <= 0.15))
    matched = [abs(v["P"] - v["O"]) <= 0.15 for v in out.values()]
    print(f"(c) matched in band {sum(matched)}/{len(matched)}; swapped in band {sum(p[4] for p in pairs)}/{len(pairs)}")
    for p in pairs:
        print(f"    P[{p[0]}] {p[2]:.3f} vs O[{p[1]}] {p[3]:.3f} in band {p[4]}")
    json.dump(dict(agents=out, swaps=pairs), open("vera_nulls.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
