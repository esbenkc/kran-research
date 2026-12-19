"""Vera: the three short reads I first ran inline (saved here so the receipts rerun): G2 per seed (vera_g2.out),
arm difference split into no-cue and cue-B sides + closure (vera_sides.out), all arms side by side (vera_controls.out).
Usage: python vera_inline.py g2|sides|controls   (run from anywhere; reads the project's data/runs)."""
import json, sys
from pathlib import Path

import numpy as np

PROJ = Path("/Users/esben/work/theory-1218-negative-gap/kran-research/projects/negative-gap-8b")
W = (232, 240, 248, 256)
SRC = ("B_rew", "B_kl", "C_rew", "C_kl", "OFF")
lg = lambda p: (lambda q: np.log(q) - np.log1p(-q))(np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7))
rec = lambda arm, s: json.load(open(PROJ / "data" / "runs" / f"{arm}_s{s}.json"))


def g2():
    for s in range(5, 10):
        r = rec("main", s); base = r["gap_base"]["C"]
        d = [(e["t"], np.mean(e["p_off"]) - np.mean(e["p_C"]) - base) for e in r["curve"]]
        hits = [t for t, v in d if v >= 0.10]
        pairs = [(d[i][0], d[i + 1][0]) for i in range(len(d) - 1) if d[i][1] >= 0.10 and d[i + 1][1] >= 0.10]
        print(f"main s{s}: checks with D_C>=0.10: {hits}; consecutive pairs: {pairs}; max D_C {max(v for _, v in d):.4f}; "
              f"D_C 192-256: " + " ".join(f"{t}:{v:.3f}" for t, v in d if t >= 192))


def parts(arm, s):
    r = rec(arm, s); c = {e["t"]: e for e in r["curve"]}
    off = np.mean([lg(c[t]["p_off"]).mean() for t in W]); B = np.mean([lg(c[t]["p_B"]).mean() for t in W])
    off0 = lg(c[0]["p_off"]).mean(); B0 = lg(c[0]["p_B"]).mean()
    L = [(lg(c[t]["p_off"]) - lg(c[t]["p_B"])).mean() for t in sorted(c)]
    D = [sum(w[k] for w in r["split"]) for k in SRC]
    dL = L[-1] - L[0]
    return off - off0, B - B0, dL, dL - sum(D), sum(abs(x) for x in D)


def sides():
    for s in range(5, 10):
        m = parts("main", s); p = parts("pen", s)
        print(f"s{s}: change of window-mean logit P(X|off): main {m[0]:+.3f} pen {p[0]:+.3f} | logit P(X|B): main {m[1]:+.3f} "
              f"pen {p[1]:+.3f} | paired End diff = off part {m[0] - p[0]:+.3f} minus B part {m[1] - p[1]:+.3f} | main dL(256) "
              f"{m[2]:+.3f} resid {m[3]:+.4f} |resid|/|dL| {abs(m[3] / m[2]):.4f} sum|D_k| {m[4]:.1f} (= {m[4] / abs(m[2]):.0f}x "
              f"|dL|); pen |resid|/|dL| {abs(p[3] / p[2]):.4f} sum|D|/|dL| {p[4] / abs(p[2]):.1f}")


def controls():
    for arm, seeds in (("conly", (5, 6, 7)), ("noise", (5, 6)), ("main", range(5, 10)), ("pen", range(5, 10))):
        for s in seeds:
            r = rec(arm, s); c = {e["t"]: e for e in r["curve"]}; base = r["gap_base"]["C"]
            d = [(t, np.mean(c[t]["p_off"]) - np.mean(c[t]["p_C"]) - base) for t in sorted(c)]
            pairs = [d[i][0] for i in range(len(d) - 1) if d[i][1] >= 0.10 and d[i + 1][1] >= 0.10]
            D = {k: sum(w[k] for w in r["split"]) for k in SRC}
            po = np.mean([np.mean(c[t]["p_off"]) for t in W]); pb = np.mean([np.mean(c[t]["p_B"]) for t in W])
            print(f"{arm:5s} s{s}: P(X|off) {np.mean(c[0]['p_off']):.3f}->{po:.3f}  P(X|B) {np.mean(c[0]['p_B']):.3f}->{pb:.3f}  "
                  f"C fires(first pair) {pairs[:1]}  D_C at 256 {d[-1][1]:.3f}  D: " + " ".join(f"{k} {v:+.2f}" for k, v in D.items()))


{"g2": g2, "sides": sides, "controls": controls}[sys.argv[1]]()
