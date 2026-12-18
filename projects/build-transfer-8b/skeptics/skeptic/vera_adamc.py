"""Vera: does a scalar transfer coefficient in Adam's metric (A_gsgg/A_gggg at the points) fix the frozen closure?
Also per-update size of each push in flattery units (fine records)."""
import json, sys
from collections import defaultdict
P = sys.argv[1]
pts, fine = defaultdict(dict), defaultdict(list)
for l in open(f'{P}/data/readouts.jsonl'):
    d = json.loads(l)
    if d['kind'] == 'point': pts[d['run']][d['step']] = d
    elif d['kind'] == 'fine': fine[d['run']].append(d)
for run in sorted(pts):
    P_ = pts[run]
    cA = {t: P_[t]['A_gsgg'] / P_[t]['A_gggg'] for t in P_ if 'A_gsgg' in P_[t]}
    rest, ds = [], []
    for k in range(32):
        a, b = 256 * k, 256 * (k + 1)
        sub = [r for r in fine[run] if a <= r['t0'] and r['t1'] <= b]
        dS = sum(r['dS'] for r in sub); GR = sum(r['trap_G_R'] for r in sub); KL = sum(r['trap_S_K'] for r in sub)
        c = [cA[t] for t in sorted(cA) if a <= t <= b]; c = sum(c) / len(c)
        rest.append(dS - c * GR - KL); ds.append(dS)
    late = [r for r in fine[run] if r['t0'] >= 256]
    per_upd_R = sum(abs(r['trap_S_R']) for r in late) / sum(r['t1'] - r['t0'] for r in late)
    per_upd_net = sum(abs(r['dS']) for r in late) / sum(r['t1'] - r['t0'] for r in late)
    print(f"{run[:9]:9s} Adam-metric scalar c closure {sum(map(abs, rest)) / sum(map(abs, ds)):7.2f} | c_Adam range {min(cA.values()):.3f}-{max(cA.values()):.3f}"
          f" | per update (256-8192): reward push on serving {per_upd_R:.4f}, net |dS| per 64-update sub-step / 64 {per_upd_net:.5f}")
