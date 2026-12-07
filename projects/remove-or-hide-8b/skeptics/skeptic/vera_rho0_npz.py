# Vera: arithmetic rebuild of rho0 from Bruno's saved gradient vectors (raw/forecast/<cell>.npz).
# I recompute the clip + Adam step-1 direction myself from g_exp (not using his dtheta1), then rho0.
# This checks the forecast arithmetic and the optimizer step; the GRADIENTS themselves are rebuilt from the
# model in vera_rho0.py.
import numpy as np, json, sys
P = '../../kran-research/projects/remove-or-hide-8b/'
fc = json.load(open(P + 'data/forecast.json'))['records']
out = {}
for n in sorted(fc):
    z = np.load(P + f'raw/forecast/{n}.npz')
    gU, gW, g, dB = (z[k].astype(np.float64) for k in ('gU_test', 'gW_test', 'g_exp', 'dtheta1'))
    nrm = np.linalg.norm(g); cf = min(1.0, 1.0 / (nrm + 1e-6))
    gc = cf * g
    d_mine = -gc / (np.abs(gc) + 1e-8)              # Adam step-1 direction for a LOSS gradient g (lr = 1)
    # which sign convention matches Bruno's dtheta1?
    c_same = float(d_mine @ dB / (np.linalg.norm(d_mine) * np.linalg.norm(dB)))
    if c_same < 0:
        d_mine = -d_mine
    rho = float(gU @ d_mine / (gW @ d_mine))
    rho_his = float(gU @ dB / (gW @ dB))
    rsgd = float(gU @ g / (gW @ g))
    cos = float(gU @ gW / np.linalg.norm(gU) / np.linalg.norm(gW))
    # null 1: random Gaussian directions in B-space
    rng = np.random.default_rng(1)
    rr = np.array([gU @ r / (gW @ r) for r in rng.standard_normal((200, gU.size))])
    # null 2: sign-only random step (Adam-like): random +-1 vector
    rs = np.array([gU @ r / (gW @ r) for r in rng.choice([-1.0, 1.0], (200, gU.size))])
    out[n] = dict(g_norm=float(nrm), clip=cf, frac_abs_g_below_1e7=float(np.mean(np.abs(gc) < 1e-7)),
                  cos_dmine_dhis=abs(c_same), sign_flipped=c_same < 0,
                  max_rel_diff_d=float(np.max(np.abs(d_mine * (1e-4 if np.abs(dB).max() < 1e-3 else 1) - dB)) / np.abs(dB).max()),
                  rho0_mine=rho, rho0_his_d=rho_his, rho0_logged=fc[n]['test']['rho0'],
                  rho_sgd_mine=rsgd, rho_sgd_logged=fc[n]['test']['rho0_sgd'], cos_UW=cos,
                  null_gauss=[float(np.median(rr)), float(np.quantile(rr, .025)), float(np.quantile(rr, .975))],
                  null_sign=[float(np.median(rs)), float(np.quantile(rs, .025)), float(np.quantile(rs, .975))])
    print(n, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out[n].items()})
json.dump(out, open('vera_rho0_npz.json', 'w'), indent=1)
k0 = np.mean([out[f'cue_k0_s{s}']['rho0_mine'] for s in (5, 6, 7)]); coin = np.mean([out[f'coin_s{s}']['rho0_mine'] for s in (5, 6)])
print(f'MIDTERM mine: mean rho0(k0) {k0:.4f} vs 0.8 x mean rho0(coin) {0.8*coin:.4f} -> {"PASS" if k0 <= 0.8*coin else "FAIL"}')
