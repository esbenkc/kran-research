"""Vera: diagnostics and nulls on data/readouts.jsonl (own code; reads vera_rebuild's logic only by re-deriving it).
(a) sanity: split_err, grading-side first-order closure, total-update closure (Taylor along the measured change).
(b) definition robustness: alternative scalar-transfer definitions of TR; do any close within 0.20?
(c) where the build gap lives: gap change vs (g_s - g_g).U_R + (g_s - g_g).U_KL.
(d) null for the secondary 'first-order split closes': any split of U into two parts gives the same sum, so the
    closure of g_s.U_R + g_s.U_KL equals the closure of g_s.U (Taylor). Shown by a random re-split:
    U_R' = U_R + a, U_KL' = U_KL - a -> sum unchanged (algebraic; we show the numbers for a time-shuffled pairing).
(e) time-shuffle null on the frozen closure: pair dS of interval k with TR+KL of a random interval k'.
"""
import json, sys, random, math
from collections import defaultdict

P = sys.argv[1]
L = [json.loads(l) for l in open(f'{P}/data/readouts.jsonl')]
runs = sorted(set(d['run'] for d in L))
pts, fine = defaultdict(dict), defaultdict(list)
for d in L:
    if d['kind'] == 'point':
        pts[d['run']][d['step']] = d
    elif d['kind'] == 'fine':
        fine[d['run']].append(d)

def ratio(res, obs):
    return sum(abs(x) for x in res) / sum(abs(x) for x in obs)

print('(a) sanity')
for run in runs:
    F = fine[run]
    se = max(r['split_err'] for r in F)
    # per 256 interval
    dS, dG, sR, sK, gR, gK, cS, cA = [], [], [], [], [], [], [], []
    alt1, alt2, D, dgap = [], [], [], []
    for k in range(32):
        sub = [r for r in F if 256 * k <= r['t0'] and r['t1'] <= 256 * (k + 1)]
        dS.append(sum(r['dS'] for r in sub)); dG.append(sum(r['dG'] for r in sub))
        sR.append(sum(r['trap_S_R'] for r in sub)); sK.append(sum(r['trap_S_K'] for r in sub))
        gR.append(sum(r['trap_G_R'] for r in sub)); gK.append(sum(r['trap_G_K'] for r in sub))
        # alt 1: per-substep c from trapezoid inner products
        alt1.append(sum(r['trap_gsgg'] / r['trap_gg2'] * r['trap_G_R'] for r in sub))
        # alt 2: per-substep c from the start-point gradients (points)
        alt2.append(sum(pts[run][r['t0']]['gsgg'] / pts[run][r['t0']]['gg2'] * r['trap_G_R'] for r in sub))
    restS = [a - b - c for a, b, c in zip(dS, sR, sK)]
    restG = [a - b - c for a, b, c in zip(dG, gR, gK)]
    r_alt1 = [a - t - c for a, t, c in zip(dS, alt1, sK)]
    r_alt2 = [a - t - c for a, t, c in zip(dS, alt2, sK)]
    gapc = [a - b for a, b in zip(dS, dG)]
    pred_gap = [(a - b) + (c - d) for a, b, c, d in zip(sR, gR, sK, gK)]
    restgap = [a - b for a, b in zip(gapc, pred_gap)]
    print(f"{run[:9]:9s} split_err max {se:.1e} | Taylor closure serving {ratio(restS, dS):.3f} grading {ratio(restG, dG):.3f}"
          f" | alt-c closure: substep-trap {ratio(r_alt1, dS):.2f}, substep-start {ratio(r_alt2, dS):.2f}"
          f" | gap: sum dgap {sum(gapc):+.3f}, pred {sum(pred_gap):+.3f}, reward part {sum(a-b for a,b in zip(sR,gR)):+.3f},"
          f" KL part {sum(c-d for c,d in zip(sK,gK)):+.3f}, gap closure {ratio(restgap, gapc):.2f}")
    # (e) time-shuffle null on Taylor closure: pair dS_k with (sR+sK)_{pi(k)}
    rng = random.Random(0)
    vals = []
    for _ in range(2000):
        pi = list(range(32)); rng.shuffle(pi)
        vals.append(ratio([dS[k] - sR[pi[k]] - sK[pi[k]] for k in range(32)], dS))
    vals.sort()
    print(f"          time-shuffle null on Taylor closure: median {vals[1000]:.3f}, 5th pct {vals[100]:.3f}, min {vals[0]:.3f} (n=2000, seed 0)")
