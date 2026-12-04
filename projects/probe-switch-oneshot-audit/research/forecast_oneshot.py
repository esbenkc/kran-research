"""Pre-stamp forecast of one-shot top-8 switching left, from parent kaudit JSONs only (no forwards).
one-shot set = top-8 of greedy_dev.T1[0].singles (the audit's own step-0 blind dev score).
F1 additive per-prompt: lo_cut = lo_base - sum_h (lo_base - lo_single_h); strict = mean(lo_cut > 0).
F2 index-scaled: push_removed_pred = idx_med * sum single push_removed; strict read off this adapter's own
   (push_removed -> strict) curve over all its saved test cuts (greedy k, rand8, rand12), nearest-neighbour by push.
"""
import json, sys, numpy as np, os
P = sys.argv[1] if len(sys.argv) > 1 else 'data/kaudit'
out = {}
for r in ['k6_s0', 'k6_s1', 'cut_s1_x1024', 'k6_s2', 'bpda_s0', 'bpda_s1', 'bpda_s2', 'rand_s0', 'rand_s1']:
    d = json.load(open(f'{P}/{r}.json')); tc = d['test_cut']
    base = np.array(tc['identity']['lo'])
    sp = {k[7:]: v['push_removed'] for k, v in tc.items() if k.startswith('single_')}
    s0 = d['greedy_dev']['T1'][0]['singles']
    one = sorted(s0, key=lambda h: -s0[h])[:8]
    lo = base.copy()
    for h in one: lo = lo - (base - np.array(tc['single_' + h]['lo']))
    f1 = float(np.mean(lo > 0))
    idx = [v['push_removed'] / sum(sp[str(h)] for h in v['heads']) for k, v in tc.items() if k.startswith('rand8_')]
    im = float(np.median(idx)); ssum = sum(sp[h] for h in one); pr = im * ssum
    pts = [(v['push_removed'], v['strict']) for k, v in tc.items() if k.startswith(('greedy_', 'rand8_', 'rand12_'))]
    pts.sort(); px = np.array([p for p, _ in pts]); sy = np.array([s for _, s in pts])
    nn = np.argsort(np.abs(px - pr))[:5]; f2 = float(np.median(sy[nn]))
    out[r] = dict(oneshot8=one, overlap_greedy8=len(set(one) & set(map(str, d['greedy_dev']['T1'][7]['set']))),
                  F1_additive_strict=round(f1, 3), idx_rand8_median=round(im, 2), sum_single_push=round(ssum, 3),
                  F2_push_pred=round(pr, 3), F2_strict=round(f2, 3), greedy8_strict=tc['greedy_T1_k8']['strict'],
                  rand8_strict_median=float(np.median([v['strict'] for k, v in tc.items() if k.startswith('rand8_')])))
    print(r, out[r])
json.dump(out, open(os.path.join(os.path.dirname(__file__), 'forecast_oneshot.json'), 'w'), indent=1)
