"""Vera: false-pass rate of candidate status rules for 'B's gap grows by update 256' in a no-effect world.

Noise model comes from the parent's (tell-chain-8b) 8-update curves: ctrl_C_s*, fresh_C_s* (10 tails, checks every
8 updates). For each tail and each metric (dev-mean logit gap of the cue being learned, and the P-gap), fit a smooth
trend (rolling 5-check median of the series, i.e. +-16 updates) and keep the residuals. Residuals give the per-check
noise SD and its lag-1 autocorrelation. Then simulate: endpoint E = mean of the 4 checks at 232,240,248,256 minus the
exact t0 value (t0 is an exact eval of the fixed start adapter, no noise). No-effect world: true drift 0, AR(1) noise
with the fitted SD/rho. A seed 'grows' when E > margin. Status YES needs >= 4 of 5 seeds.
Also: how big a true rise is needed for 80% power, and what the coupling-only world (parent main_C) gives.
"""
import glob, json
import numpy as np

PARENT = "/Users/esben/work/theory-1127-tell-chain/kran-research/projects/tell-chain-8b/data/chain"
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7)) - np.log1p(-np.clip(p, 1e-7, 1 - 1e-7))


def series(f, metric):
    c = json.load(open(f))["curve"]
    t, v = [], []
    for e in c:
        if "p_C" not in e:
            continue
        po, pc = np.array(e["p_off"]), np.array(e["p_C"])
        t.append(e["t"])
        v.append((lg(po) - lg(pc)).mean() if metric == "logit" else po.mean() - pc.mean())
    return np.array(t), np.array(v)


def resid(v, w=5):
    h = w // 2
    tr = np.array([np.median(v[max(0, i - h):i + h + 1]) for i in range(len(v))])
    return (v - tr)[h:-h]


rng = np.random.default_rng(1218)
out = {}
files = sorted(glob.glob(f"{PARENT}/ctrl_C_s*.json")) + sorted(glob.glob(f"{PARENT}/fresh_C_s*.json"))
for metric in ["logit", "pgap"]:
    R, rhos = [], []
    for f in files:
        t, v = series(f, metric)
        r = resid(v)
        R.append(r)
        rhos.append(np.corrcoef(r[:-1], r[1:])[0, 1])
    allr = np.concatenate(R)
    sd = allr.std(ddof=1)
    rho = float(np.median(rhos))
    # simulate window mean of 4 AR(1) checks
    n = 200_000
    e = np.empty((n, 4))
    e[:, 0] = rng.normal(0, sd, n)
    for k in range(1, 4):
        e[:, k] = rho * e[:, k - 1] + np.sqrt(1 - rho**2) * rng.normal(0, sd, n)
    E = e.mean(1)
    sdE = E.std()
    print(f"[{metric}] n_tails {len(files)} n_resid {len(allr)} per-check noise sd {sd:.4f} lag1 rho {rho:.2f}"
          f" -> sd of 4-check window mean {sdE:.4f}")
    for m in [0.0, 0.5 * sdE, 1.0 * sdE, 1.5 * sdE, 2.0 * sdE]:
        p1 = (E > m).mean()
        p45 = sum(__import__("math").comb(5, k) * p1**k * (1 - p1) ** (5 - k) for k in (4, 5))
        print(f"   margin {m:.4f} ({m / sdE:.1f} sd): P(seed grows | no effect) {p1:.3f}; P(>=4/5 | no effect) {p45:.4f}")
    out[metric] = (sd, rho, sdE)
print("Note: seed-to-seed spread of the TRUE drift is not in this noise model; it only adds to the null spread.")
