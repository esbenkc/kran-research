"""Vera: false-YES and power of Felix's frozen rule (#35527) on the frozen Pythia grid, before data.

Rule: OLS dF_i ~ a + c dL_i over intervals except init (i=0) and B; residual e_i;
m_i = MAD of residuals of the 10 grid-nearest intervals (by index; excluding i, B, init); z_i = e_i/m_i.
Pass iff dF_B < 0 and -z_B >= 2*q95(-z_others) and -z_B is rank 1 among N>=19 others.
CONFIRMED iff >= 3 of 4 seeds pass.  Noise models are labelled; 'misfit' and 'kink' are structured nulls."""
import numpy as np, json, sys
rng = np.random.default_rng(0)
grid = [0,1,2,4,8,16,32,64,128,256,512,1000,2000,3000,4000,5000,6000,8000,10000,12000,16000,20000,24000,32000,40000,48000,64000,80000,96000,112000,128000,143000]
t = np.array(grid, float); n = len(t) - 1
L = 2.5 + 8.4 * (t + 50) ** -0.25 * 50 ** 0.25 / 1.0   # loss 10.9 at init -> ~3 late (shape only matters)
dL = np.diff(L)
dlogt = np.diff(np.log(t + 1))
warm_end = 1430  # Pythia warmup: 1% of 143k steps

def rule(dF, B):
    idx = [i for i in range(n) if i != 0 and i != B]
    X = np.c_[np.ones(len(idx)), dL[idx]]
    coef, *_ = np.linalg.lstsq(X, dF[idx], rcond=None)
    e = dF - (coef[0] + coef[1] * dL)
    z = np.empty(n)
    for i in range(1, n):
        cand = [j for j in idx if j != i]
        near = sorted(cand, key=lambda j: (abs(j - i), j))[:10]
        r = e[near]
        m = np.median(np.abs(r - np.median(r)))
        z[i] = e[i] / m
    others = -z[idx]
    q95 = np.quantile(others, 0.95)
    return bool(dF[B] < 0 and -z[B] >= 2 * q95 and -z[B] > others.max() and len(idx) >= 19), -z[B], q95

def draw(model, B, k):
    base = 0.05 * dL  # F falls with loss (c > 0 since dL < 0 -> dF < 0)
    sd = 0.3 * np.abs(base) + 1e-5
    if model == "gauss":
        eps = rng.normal(0, sd)
    elif model == "t3":
        eps = sd * rng.standard_t(3, n)
    elif model == "misfit":   # F also driven by log-step, not only by loss
        eps = rng.normal(0, sd) - 0.004 * dlogt
    elif model == "kink":     # generic shift at warmup end, independent of the mechanism
        eps = rng.normal(0, sd)
        kink = int(np.searchsorted(t, warm_end)) - 1
        eps[kink] -= 6 * sd[kink]
    dF = base + eps
    dF[B] -= k * sd[B]
    return dF

out = {}
for model in ["gauss", "t3", "misfit", "kink"]:
    for k in [0, 3, 5, 8]:
        rates = {}
        for B in range(1, n):
            p = np.mean([rule(draw(model, B, k), B)[0] for _ in range(300)])
            rates[int(grid[B])] = round(float(p), 3)
        vals = np.array(list(rates.values()))
        conf = lambda p: sum(__import__('math').comb(4, j) * p**j * (1-p)**(4-j) for j in (3, 4))
        out[f"{model}_k{k}"] = {"per_seed_mean": round(float(vals.mean()), 4), "per_seed_max": float(vals.max()),
                                 "argmax_birth_step": int(grid[1 + int(vals.argmax())]),
                                 "P_confirm_at_max": round(conf(vals.max()), 4), "by_birth_start": rates}
        print(model, k, out[f"{model}_k{k}"]["per_seed_mean"], vals.max(), grid[1 + int(vals.argmax())], round(conf(vals.max()), 4), flush=True)
json.dump(out, open("vera_rule_sim.json", "w"), indent=1)
