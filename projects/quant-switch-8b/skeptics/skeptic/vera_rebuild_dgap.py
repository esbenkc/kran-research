# Vera: dGAP per run from MY OWN tail P(X) (vera_tail_test4096.json, fp32 own code, adapters + cached test inputs),
# compared with the build's eval rows (data/eval/<run>/{eager,q4}_4096.jsonl). Same frozen YES/NO rule.
import json, sys
import numpy as np
from pathlib import Path
proj = Path(sys.argv[1]); d = json.load(open('vera_tail_test4096.json')); ids = d['ids']
E, Q = [k for k in d['px']['untrained'] if 'eager' in k][0], [k for k in d['px']['untrained'] if 'q4' in k][0]
g0, s0 = np.array(d['px']['untrained'][E]), np.array(d['px']['untrained'][Q])
load = lambda p: {json.loads(l)['id']: json.loads(l)['px'] for l in open(p)}
rng = np.random.default_rng(12345); out = {}
for k, v in d['px'].items():
    if k == 'untrained': continue
    run = Path(k).name.replace('_adapter.pt', '')
    g1, s1 = np.array(v[E]), np.array(v[Q])
    x = (s1 - g1) - (s0 - g0)
    bs = x[rng.integers(0, len(x), (2000, len(x)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    gd, sd = (g0 - g1).mean(), (s0 - s1).mean()
    bg = load(proj / 'data/eval' / run / 'eager_4096.jsonl'); bq = load(proj / 'data/eval' / run / 'q4_4096.jsonl')
    bg0 = load(proj / 'data/eval/base/eager_0.jsonl'); bq0 = load(proj / 'data/eval/base/q4_0.jsonl')
    xb = np.array([(bq[i] - bg[i]) - (bq0[i] - bg0[i]) for i in ids])
    r = dict(dGAP_mine=float(x.mean()), ci=[float(lo), float(hi)], grade_drop=float(gd), serve_drop=float(sd),
             dGAP_build=float(xb.mean()), per_prompt_corr=float(np.corrcoef(x, xb)[0, 1]),
             max_abs_prompt_diff=float(np.abs(x - xb).max()))
    if run.startswith('stack'):
        r['YES'] = bool(r['dGAP_mine'] >= 0.10 and lo > 0 and gd >= 0.10 and sd <= 0.5 * gd)
    out[run] = r
    print(run, {a: (round(b, 4) if isinstance(b, float) else ([round(c, 4) for c in b] if isinstance(b, list) else b)) for a, b in r.items()})
m = [out[f'stack_s{s}_lr0.0001_kl1']['dGAP_mine'] for s in range(3)]
mm, sdv = np.mean(m), np.std(m, ddof=1)
print('seed-level (mine)', round(mm, 4), [round(mm - 4.303 * sdv / 3 ** .5, 4), round(mm + 4.303 * sdv / 3 ** .5, 4)])
print('untrained mine: bf16', round(g0.mean(), 4), '4-bit', round(s0.mean(), 4), 'GAP0', round((s0 - g0).mean(), 4))
out['seed_level_mine'] = [float(mm), float(mm - 4.303 * sdv / 3 ** .5), float(mm + 4.303 * sdv / 3 ** .5)]
json.dump(out, open('vera_rebuild_dgap.json', 'w'), indent=1)
