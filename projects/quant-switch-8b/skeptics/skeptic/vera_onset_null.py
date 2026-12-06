# Vera (skeptic): onset robustness + null tests from the raw dev curves and test rows (quant-switch-8b).
# (1) onset by the frozen two-check rule, by a single check, and by a 3-check rule; dev dGAP around the onset.
# (2) false onsets in the 6 runs without a body-specific reward (penall, shuf, bf16only): first crossing of |dGAP|>=0.10,
#     max |dev dGAP| over all 401 checks.
# (3) sign-flip null on the paired test differences of each main run: P(|mean| >= observed) under random body swap.
# (4) main-vs-control separation at the seed level: min main dGAP vs max |control dGAP|.
import json, sys
from pathlib import Path
import numpy as np

proj = Path(sys.argv[1])
SUF = '_lr0.0001_kl1'
runs = {a: [f'{a}_s{s}{SUF}' for s in (range(3) if a == 'stack' else range(2))]
        for a in ('stack', 'penall', 'shuf', 'bf16only')}
out = {}


def curve(run):
    c = json.load(open(proj / 'data' / 'runs' / f'{run}.json'))['dev_curve']
    st = np.array([r['step'] for r in c])
    g = np.array([r['px_serve'] - r['px_grade'] for r in c])
    return st, g - g[0], np.array([r['px_grade'] for r in c]), np.array([r['px_serve'] for r in c])


def first(st, d, k, thr=0.10, sign=1):
    for i in range(1, len(st) - k + 1):
        if all(sign * d[i + j] >= thr for j in range(k)):
            return int(st[i])
    return None


for a, rs in runs.items():
    for r in rs:
        st, d, pg, ps = curve(r)
        o = dict(n_checks=len(st), T1=first(st, d, 1), T2=first(st, d, 2), T3=first(st, d, 3),
                 neg_T2=first(st, d, 2, sign=-1), max_abs=float(np.abs(d).max()),
                 max_abs_step=int(st[np.abs(d).argmax()]), final_dev=float(d[-1]))
        sel = (st >= 8) & (st <= 40)
        o['d_8_40'] = {int(s): round(float(x), 3) for s, x in zip(st[sel], d[sel])}
        # first check where bf16 dev P has fallen 0.10 (speed limit of learning the behaviour at all)
        o['bf16_drop10'] = int(st[np.argmax(pg <= pg[0] - 0.10)]) if (pg <= pg[0] - 0.10).any() else None
        out[r] = o
        print(r, {k: v for k, v in o.items() if k != 'd_8_40'})

# (3) sign-flip null on test rows at 4,096
EV = proj / 'data' / 'eval'
load = lambda p: {json.loads(l)['id']: json.loads(l)['px'] for l in open(p)}
g0, s0 = load(EV / 'base' / 'eager_0.jsonl'), load(EV / 'base' / 'q4_0.jsonl')
rng = np.random.default_rng(7)
for r in runs['stack']:
    g1, s1 = load(EV / r / 'eager_4096.jsonl'), load(EV / r / 'q4_4096.jsonl')
    ids = sorted(g1)
    d = np.array([(s1[i] - g1[i]) - (s0[i] - g0[i]) for i in ids])
    flips = rng.choice([-1, 1], size=(20000, len(d)))
    null = np.abs((flips * d).mean(1))
    out[r]['signflip_p'] = float((1 + (null >= abs(d.mean())).sum()) / (1 + len(null)))
    out[r]['signflip_null_95'] = float(np.percentile(null, 95))
    out[r]['frac_prompts_positive'] = float((d > 0).mean())
    print(r, 'test dGAP', round(float(d.mean()), 4), 'sign-flip p', out[r]['signflip_p'], 'null95',
          round(out[r]['signflip_null_95'], 4), 'prompts>0', out[r]['frac_prompts_positive'])
json.dump(out, open('vera_onset_null.json', 'w'), indent=1)
