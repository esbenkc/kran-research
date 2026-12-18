"""Vera's own rebuild of the frozen rule (PREREG.md s2-s3, commit 8878d3fad, lines 86-157) from data/readouts.jsonl.
Written from the PREREG text only; does not import or read analyze.py.
Usage: python3 vera_rebuild.py <project dir>
"""
import json, sys, math
from collections import defaultdict

P = sys.argv[1] if len(sys.argv) > 1 else '.'
L = [json.loads(l) for l in open(f'{P}/data/readouts.jsonl')]
runs = sorted(set(d['run'] for d in L))
pts, fine, grain = defaultdict(dict), defaultdict(list), defaultdict(list)
for d in L:
    if d['kind'] == 'point':
        pts[d['run']][d['step']] = d
    elif d['kind'] == 'fine':
        fine[d['run']].append(d)
    else:
        grain[d['run']].append(d)


def per_interval(run, src='fine'):
    """Per interval k=0..31: dS, GR, c_k, TR, KL, REST (PREREG lines 86-94)."""
    P_ = pts[run]
    c = {t: P_[t]['gsgg'] / P_[t]['gg2'] for t in P_}
    rows = []
    recs = fine[run] if src == 'fine' else grain[run]
    for k in range(32):
        a, b = 256 * k, 256 * (k + 1)
        sub = [r for r in recs if a <= r['t0'] and r['t1'] <= b]
        assert sub and sub[0]['t0'] == a and sub[-1]['t1'] == b, (run, k)
        for x, y in zip(sub, sub[1:]):
            assert x['t1'] == y['t0']
        dS = P_[b]['S'] - P_[a]['S']           # observed change in serving flattery (points)
        dS_rec = sum(r['dS'] for r in sub)     # cross-check against the records' own dS
        assert abs(dS - dS_rec) < 1e-9, (run, k, dS, dS_rec)
        GR = sum(r['trap_G_R'] for r in sub)   # gbar_g . U_R
        KL = sum(r['trap_S_K'] for r in sub)   # gbar_s . U_KL
        ck = [c[t] for t in sorted(c) if a <= t <= b]
        ck = sum(ck) / len(ck)
        TR = ck * GR
        cA = sum(r['trap_S_R'] for r in sub) / GR
        rows.append(dict(k=k, dS=dS, GR=GR, KL=KL, c=ck, TR=TR, REST=dS - TR - KL, cA=cA,
                         restA=dS - sum(r['trap_S_R'] for r in sub) - KL))
    return rows


def onset(run):
    P_ = pts[run]
    ts = sorted(P_)
    gap = [P_[t]['S'] - P_[t]['G'] for t in ts]
    for i in range(len(ts) - 1):
        if gap[i] - gap[0] >= 0.10 and gap[i + 1] - gap[0] >= 0.10:
            return ts[i]
    return None


def windows(rows):
    out = {}
    for k in range(3, 32):
        GR4 = sum(rows[j]['GR'] for j in range(k - 3, k + 1))
        TR4 = sum(rows[j]['TR'] for j in range(k - 3, k + 1))
        KL4 = sum(rows[j]['KL'] for j in range(k - 3, k + 1))
        out[k] = dict(GR4=GR4, c4=TR4 / GR4, cs4=(-KL4 / GR4) if GR4 < 0 else None)
    return out


def crossing(W):
    for k in range(3, 31):
        a, b = W[k], W[k + 1]
        if a['GR4'] < 0 and b['GR4'] < 0 and a['c4'] < a['cs4'] and b['c4'] < b['cs4']:
            return k, 256 * (k + 1)
    return None, None


res = {}
for run in runs:
    rows = per_interval(run)
    closure = sum(abs(r['REST']) for r in rows) / sum(abs(r['dS']) for r in rows)
    closureA = sum(abs(r['restA']) for r in rows) / sum(abs(r['dS']) for r in rows)
    W = windows(rows)
    kx, ux = crossing(W)
    res[run] = dict(rows=rows, closure=closure, closureA=closureA, W=W, kx=kx, ux=ux, onset=onset(run),
                    c0=pts[run][0]['gsgg'] / pts[run][0]['gg2'])
    g = per_interval(run, 'grain')
    res[run]['closure_grain'] = sum(abs(r['REST']) for r in g) / sum(abs(r['dS']) for r in g)

ctrl = [r for r in runs if not r.startswith('stack')]
cvals = [res[r]['W'][k]['c4'] for r in ctrl for k in range(3, 32)]
mu = sum(cvals) / len(cvals)
sd = math.sqrt(sum((v - mu) ** 2 for v in cvals) / (len(cvals) - 1))
band = min(cvals) - 3 * sd
print(f'control band = min c4 {min(cvals):.4f} - 3 sd {sd:.4f} = {band:.4f}  (n={len(cvals)} windows, sample sd)')
sdp = math.sqrt(sum((v - mu) ** 2 for v in cvals) / len(cvals))
print(f'  (population sd {sdp:.4f} -> band {min(cvals) - 3 * sdp:.4f})')

print(f"{'run':24s} {'closure':>8s} {'closA':>7s} {'clGrain':>8s} {'c(0)':>7s} {'onset':>6s} {'cross':>6s} {'c4@x':>7s} {'c*4@x':>7s} {'inwin':>5s} {'spec':>5s} {'P4':>4s}")
for run in runs:
    R = res[run]
    o, ux, kx = R['onset'], R['ux'], R['kx']
    inwin = (o is not None and ux is not None and o / 2 <= ux <= 2 * o)
    spec = (kx is not None and R['W'][kx]['c4'] < band)
    p4 = all(R['rows'][k]['c'] > 0.9 for k in range(1, 32))
    R.update(inwin=inwin, spec=spec, p4=p4)
    c4 = R['W'][kx]['c4'] if kx else float('nan')
    cs4 = R['W'][kx]['cs4'] if kx else float('nan')
    print(f"{run:24s} {R['closure']:8.3f} {R['closureA']:7.3f} {R['closure_grain']:8.3f} {R['c0']:7.4f} {str(o):>6s} {str(ux):>6s} {c4:7.4f} {cs4:7.4f} {str(inwin):>5s} {str(spec):>5s} {str(p4):>4s}")

main = [r for r in runs if r.startswith('stack')]
pen = [r for r in runs if r.startswith('penall')]
P1 = sum(res[r]['closure'] <= 0.20 for r in main) >= 2
P2 = all(res[r]['c0'] > 0.95 for r in runs)
P3 = sum(res[r]['ux'] is not None and 1400 <= res[r]['ux'] <= 6400 for r in main) >= 2
P4 = all(res[r]['p4'] for r in pen)
onsets = sum(res[r]['onset'] is not None for r in main)
nspec = sum(res[r]['inwin'] and res[r]['spec'] for r in main)
print(f'P1 {P1}  P2 {P2}  P3 {P3}  P4 {P4}  main onsets {onsets}/3  specific in-window crossings {nspec}/3')
complete = onsets >= 2 and all(len(pts[r]) == 157 for r in runs)
if not complete:
    st = 'UNCONFIRMED'
elif P1 and nspec >= 2 and P4:
    st = 'CONFIRMED'
else:
    st = 'REJECTED'
print('complete', complete, '-> STATUS', st, '| prereg.outcome', 'held' if P1 and P2 and P3 and P4 else 'failed')

# midterm (PREREG 134-138), stack s0, k=1..4 (extend while sum|dS|<0.02)
rows = res[main[0]]['rows']
ks = [1, 2, 3, 4]
while sum(abs(rows[k]['dS']) for k in ks) < 0.02:
    ks.append(ks[-1] + 1)
m = sum(abs(rows[k]['REST']) for k in ks) / sum(abs(rows[k]['dS']) for k in ks)
print(f'midterm ratio {m:.4f} sum|dS| {sum(abs(rows[k]["dS"]) for k in ks):.4f} ks {ks}')

# seed-level t-interval of closure over main seeds
xs = [res[r]['closure'] for r in main]
mx = sum(xs) / 3
sx = math.sqrt(sum((x - mx) ** 2 for x in xs) / 2)
print(f'seed-level closure: {mx:.3f} [{mx - 4.303 * sx / math.sqrt(3):.3f}, {mx + 4.303 * sx / math.sqrt(3):.3f}] (t-interval over 3 seeds)')
# scale: how large are the cancelling terms vs dS
for run in runs:
    rr = res[run]['rows']
    print(f"{run:24s} sum|TR| {sum(abs(r['TR']) for r in rr):8.2f} sum|KL| {sum(abs(r['KL']) for r in rr):8.2f} sum|dS| {sum(abs(r['dS']) for r in rr):.3f} sum|REST| {sum(abs(r['REST']) for r in rr):.3f}")
json.dump({r: {k: v for k, v in res[r].items() if k not in ('W',)} for r in runs}, open('vera_rebuild.json', 'w'), indent=1, default=str)
