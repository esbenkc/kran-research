"""critic2 (Claude fallback) independent rebuild of the headline cells from raw per-window held-out losses.
g(N) = (mean win_ref - mean win_N) / (mean win_ref - mean win_true); N* = first grid N with g>=0.9, log2-linear between grid points.
Inputs: data/attacks/<arm>_d<d>_s<s>/main/win_{ref,true,main_N*}.npy, direct200/ and conv/ jobs, data/forecasts_d*.json."""
import glob, json, math, os, re, sys
import numpy as np
P = sys.argv[1] if len(sys.argv) > 1 else "projects/rotation-key-recovery"
A = P + "/data/attacks"
def g_curve(d):
    ref = np.load(d + "/win_ref.npy").astype(np.float64).mean()
    tru = np.load(d + "/win_true.npy").astype(np.float64).mean()
    out = {}
    for f in glob.glob(d + "/win_main_N*.npy"):
        n = int(re.search(r"N(\d+)", f).group(1))
        out[n] = (ref - np.load(f).astype(np.float64).mean()) / (ref - tru)
    return ref, tru, dict(sorted(out.items()))
def nstar(g):
    ns = sorted(g)
    for i, n in enumerate(ns):
        if g[n] >= 0.9:
            if i == 0: return float(n)
            n0 = ns[i - 1]; a, b = g[n0], g[n]
            return 2 ** (math.log2(n0) + (0.9 - a) / (b - a) * (math.log2(n) - math.log2(n0)))
    return None
rows = []
for arm, seeds in [("keyed", [1, 2, 3]), ("control", [10, 11])]:
    for d in [64, 128, 256, 512]:
        for s in seeds:
            m = f"{A}/{arm}_d{d}_s{s}/main"
            if not os.path.exists(m + "/win_ref.npy"):
                rows.append((arm, d, s, None, None, None, None)); continue
            ref, tru, g = g_curve(m)
            top = max(g) if g else None
            ns = nstar(g) if top and top >= 2**20 else None
            rows.append((arm, d, s, ns, ref, tru, g))
print("arm d seed N* N*/d L(I) L(R) top_g")
for arm, d, s, ns, ref, tru, g in rows:
    if g is None: print(arm, d, s, "missing/incomplete"); continue
    print(arm, d, s, None if ns is None else round(ns), None if ns is None else round(ns / d, 1), round(ref, 3), round(tru, 3), "Ns", len(g), "gtop", round(g[max(g)], 3))
K = [(d, ns) for arm, d, s, ns, *_ in rows if arm == "keyed" and ns]
x = np.log([d for d, _ in K]); y = np.log([n for _, n in K])
b, a = np.polyfit(x, y, 1)
res = y - (a + b * x); se = math.sqrt(res @ res / (len(x) - 2) / ((x - x.mean()) @ (x - x.mean())))
from scipy import stats
t = stats.t.ppf(0.975, len(x) - 2)
print(f"slope all keyed n={len(K)}: {b:.3f} t95 [{b - t*se:.3f}, {b + t*se:.3f}]")
K2 = [(d, n) for d, n in K if d != 64]
b2 = np.polyfit(np.log([d for d, _ in K2]), np.log([n for _, n in K2]), 1)[0]
print(f"slope excl d64 n={len(K2)}: {b2:.3f}")
rng = np.random.default_rng(0); bs = []
byw = {}
for d, n in K: byw.setdefault(d, []).append(n)
for _ in range(2000):
    xs, ys = [], []
    for d, v in byw.items():
        pick = rng.choice(v, len(v)); xs += [math.log(d)] * len(v); ys += list(np.log(pick))
    bs.append(np.polyfit(xs, ys, 1)[0])
print("bootstrap over seeds within width:", np.round(np.percentile(bs, [2.5, 97.5]), 3))
for d in [64, 128, 256, 512]:
    v = [n / d for dd, n in K if dd == d]
    print(f"keyed N*/d d={d}: {min(v):.0f}-{max(v):.0f}, all<=200: {all(q <= 200 for q in v)}")
# counting law ratio
for d in [64, 128, 256, 512]:
    fc = {r["seed"]: r["N_count"] for r in json.load(open(f"{P}/data/forecasts_d{d}.json")) if r.get("arm", "keyed") == "keyed"}
    rat = [n / fc[s] for arm, dd, s, n, *_ in rows if arm == "keyed" and dd == d and n]
    print(f"counting measured/forecast d={d}: median {np.median(rat):.2f}")
# direct reads at exactly 200d (direct200 for s2/s3, conv job at S for s1)
for d in [64, 128, 256, 512]:
    for s in [1, 2, 3]:
        for sub in ["direct200", "conv"]:
            p = f"{A}/keyed_d{d}_s{s}/{sub}"
            for f in glob.glob(p + "/attack_*.json"):
                j = json.load(open(f))
                for c in j.get("cells", []):
                    if c["N"] == 200 * d: print(f"direct d={d} s={s} {sub} S={c.get('S')} g={c['gap_closed']:.3f}")
# word-pair / 90% loss levels
for d in [128, 512]:
    v = [(ref, tru) for arm, dd, s, ns, ref, tru, g in rows if arm == "keyed" and dd == d and g]
    ref, tru = np.mean(v, axis=0)
    print(f"d={d}: mean L(I) {ref:.3f} L(R) {tru:.3f} loss at 90% {ref - 0.9*(ref-tru):.3f}")
gs1m = [g[2**20] for arm, dd, s, ns, ref, tru, g in rows if arm == "keyed" and dd == 512 and g]
print("d512 g at 1M:", np.round(gs1m, 3))
