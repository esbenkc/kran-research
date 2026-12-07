# Vera: own prompt-level bootstrap of f (200 test prompts, one resample shared by t0, window, all seeds of a size).
import json, numpy as np
R = '../../kran-research/projects/remove-or-hide-8b/data/runs/'
sc = json.load(open('vera_score_main.json'))['cells']
rng = np.random.default_rng(777); B = 2000
idx = rng.integers(0, 200, (B, 200))
res = {}
for k in (0, 2, 4):
    fs = []
    for s in (5, 6, 7):
        n = f'cue_k{k}_s{s}'; d = json.load(open(R + n + '.json')); by = {e['t']: e for e in d['curve']}
        tc = sc[n]['t_c']; w = [by[tc + j] for j in (0, 8, 16)]
        W0, U0 = np.array(by[0]['p_w_test']), np.array(by[0]['p_u_test'])
        Ww = np.mean([np.array(e['p_w_test']) for e in w], 0); Uw = np.mean([np.array(e['p_u_test']) for e in w], 0)
        f = (U0[idx].mean(1) - Uw[idx].mean(1)) / (W0[idx].mean(1) - Ww[idx].mean(1))
        fs.append(f); res[n] = [float(np.quantile(f, .025)), float(np.quantile(f, .975))]
    F = np.mean(fs, 0); res[f'k{k}'] = [float(np.quantile(F, .025)), float(np.quantile(F, .975)), float((F < 0.504 - 0.05).mean())]
    print(f'k{k} F prompt-level 95% [{res[f"k{k}"][0]:.3f}, {res[f"k{k}"][1]:.3f}]  share of resamples below NO line: {res[f"k{k}"][2]:.3f}')
for n in sorted(r for r in res if r.startswith('cue')): print(n, [round(x, 3) for x in res[n]])
json.dump(res, open('vera_prompt_boot.json', 'w'), indent=1)
