# Vera: compare my model-level rebuild (vera_rho0_s*.json, own gradients from the model) with data/forecast.json.
import json, numpy as np
fc = json.load(open('../../kran-research/projects/remove-or-hide-8b/data/forecast.json'))['records']
rows = []
for s in (5, 6, 7):
    mine = json.load(open(f'vera_rho0_s{s}.json'))
    for k in (0, 2, 4):
        if f'k{k}' not in mine: rows.append((s, k, None)); continue
        m = mine[f'k{k}']; b = fc[f'cue_k{k}_s{s}']['test']
        nr = np.array(m['null_rand_rho'])
        rows.append((s, k, dict(rho0_mine=m['rho0'], rho0_build=b['rho0'], d=m['rho0'] - b['rho0'],
                                rsgd_mine=m['rho_sgd'], rsgd_build=b['rho0_sgd'], cos_mine=m['cos_UW'], cos_build=b['cos_gU_gW'],
                                pU_mine=m['pU_test'], pU_build=b['pu0'], pW_mine=m['pW_test'], pW_build=b['pw0'],
                                null_median=float(np.median(nr)), clip=m['clip'], share=m['share_frob'])))
for s, k, r in rows:
    print(f's{s} k{k}', 'MISSING' if r is None else ' '.join(f'{a}={v:.5f}' for a, v in r.items()))
ok = [r for _, _, r in rows if r]
print('max |rho0 mine - build| = %.4f over %d cells; max |cos diff| = %.2e; max |pW diff| = %.4f' % (
    max(abs(r['d']) for r in ok), len(ok), max(abs(r['cos_mine'] - r['cos_build']) for r in ok), max(abs(r['pW_mine'] - r['pW_build']) for r in ok)))
k0 = np.mean([r['rho0_mine'] for s, k, r in rows if k == 0 and r]); print('midterm (mine, model-level): mean rho0(k0) %.4f vs 0.80 -> %s' % (k0, 'PASS' if k0 <= .8 else 'FAIL'))
json.dump([dict(seed=s, k=k, **(r or {})) for s, k, r in rows], open('vera_rho0_compare.json', 'w'), indent=1)
