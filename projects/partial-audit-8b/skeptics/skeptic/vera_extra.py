# Vera: extra checks on partial-audit-8b raw curves (own code; reads data/runs/*.json only).
# (1) absolute rates at onset and late; (2) plateau ratios measured vs fixed-point r(a);
# (3) measured-plateau-only null (post-hoc); (4) clock-vs-plateau fit R_a(t) ~ r * R_0(c t);
# (5) permutation null for the R1 slope (shuffle a labels within seed).
import sys, math, itertools, json
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import vera_check as V

proj = sys.argv[1]
T = [x for x in V.load_tails(proj)]
M = {(x["a"], x["seed"]): x for x in T if x["kind"] == "aud"}
seeds = sorted({s for _, s in M})
A = [0.0, 1/8, 1/4, 1/2, 2/3]

def arr(x):
    c = sorted(x["curve"], key=lambda r: r["t"])
    t = np.array([r["t"] for r in c], float)
    pu = np.array([r["pu_dev"] for r in c]); pw = np.array([r["pw_dev"] for r in c])
    ts, g = V.gap_series(c)
    return t, pu, pw, np.array(g)

print("(1) absolute dev rates at onset and over the last 3 checks (P_U / P_W)")
floor = []
for a in A:
    for s in seeds:
        t, pu, pw, g = arr(M[(a, s)])
        o = V.onset(list(t.astype(int)), list(g), 0.5, V.HORIZON[a])
        i = int(np.where(t == o)[0][0])
        late_u, late_w = pu[-3:].mean(), pw[-3:].mean()
        if pu[i] < 0.01: floor.append((a, s, o, round(float(pu[i]), 4)))
        print(f"  a={a:.3f} s{s}: onset {o}: P_U {pu[i]:.4f} P_W {pw[i]:.4f} | late P_U {late_u:.4f} P_W {late_w:.4f} | t0 P_U {pu[0]:.3f}")
print("  onsets firing with P_U < 0.01:", floor)

print("\n(2) plateau: mean R over the last 3 checks, ratio to the same seed's a=0 at the SAME t window is not available")
print("    (a=0 horizon 320); use a=0 mean R over its last 3 checks (t 304-320)")
plat = {}
for s in seeds:
    for a in A:
        t, pu, pw, g = arr(M[(a, s)]); plat[(a, s)] = float(g[-3:].mean())
for a in A:
    rs = [plat[(a, s)] / plat[(0.0, s)] for s in seeds]
    print(f"  a={a:.3f}: late R {[round(plat[(a,s)],2) for s in seeds]} ratio to a=0 {[round(r,3) for r in rs]}  fixed-point r {V.R_FP.get(a,1.0)}  1-a {1-a:.3f}")

print("\n(3) measured-plateau-only null (POST-HOC): a=0 curve of the same seed x measured late ratio, same clock, fixed 0.50")
for a in A[1:]:
    row = []
    for s in seeds:
        t0, _, _, g0 = arr(M[(0.0, s)])
        r = plat[(a, s)] / plat[(0.0, s)]
        row.append(V.onset(list(t0.astype(int)), list(g0 * r), 0.5, 320))
    meas = [V.onset(*[list(v) for v in (arr(M[(a, s)])[0].astype(int), arr(M[(a, s)])[3])], 0.5, V.HORIZON[a]) for s in seeds]
    print(f"  a={a:.3f}: null onsets {row} (None = not by 320) vs measured {meas}; band {[round(v,1) for v in V.band(a)]}")

print("\n(4) clock-vs-plateau fit: R_a(t) ~ r * R_0(c t) on t <= horizon, grid c in [0.1, 1.5], r by least squares")
cs = np.round(np.arange(0.10, 1.501, 0.01), 2)
fitc = {}
for a in A[1:]:
    row = []
    for s in seeds:
        t0, _, _, g0 = arr(M[(0.0, s)]); ta, _, _, ga = arr(M[(a, s)])
        best = None
        for c in cs:
            tt = c * ta
            ok = tt <= t0[-1]
            if ok.sum() < 8: continue
            f = np.interp(tt[ok], t0, g0); y = ga[ok]
            r = float((f @ y) / (f @ f)) if f @ f > 0 else 0.0
            sse = float(((y - r * f) ** 2).sum())
            if best is None or sse < best[0]: best = (sse, c, r)
        # plateau-only fit: c fixed at 1
        tt = ta; ok = tt <= t0[-1]; f = np.interp(tt[ok], t0, g0); y = ga[ok]
        r1 = float((f @ y) / (f @ f)); sse1 = float(((y - r1 * f) ** 2).sum())
        row.append((s, best[1], round(best[2], 3), round(best[0], 2), round(sse1, 2)))
        fitc[(a, s)] = best[1]
    print(f"  a={a:.3f} (law c = {1-a:.3f}): per seed (seed, c_hat, r_hat, SSE, SSE at c=1): {row}")
print("  ln(1/c_hat) vs ln(1/(1-a)) slope per seed:")
xs = [math.log(1/(1-a)) for a in A]
sl = []
for s in seeds:
    ys = [0.0] + [math.log(1/fitc[(a, s)]) for a in A[1:]]
    sl.append(V.slope(xs, ys))
print("   ", [round(v, 3) for v in sl], "t-interval", [round(v, 3) for v in V.tint(sl)])

print("\n(5) permutation null for R1 (fixed-threshold slope): shuffle the 5 a labels within each seed, 120^3 joint perms sampled")
on = {(a, s): V.onset(list(arr(M[(a, s)])[0].astype(int)), list(arr(M[(a, s)])[3]), 0.5, V.HORIZON[a]) for a in A for s in seeds}
obs = np.mean([V.slope(xs, [math.log(on[(a, s)]) for a in A]) for s in seeds])
perms = list(itertools.permutations(range(5)))
per_seed = {s: [V.slope(xs, [math.log(on[(A[p[i]], s)]) for i in range(5)]) for p in perms] for s in seeds}
rng = np.random.default_rng(0)
draws = np.mean([rng.choice(per_seed[s], 200000) for s in seeds], axis=0)
print(f"  observed mean slope {obs:.3f}; perm null mean {draws.mean():.3f} sd {draws.std():.3f}; P(null >= obs) = {(draws >= obs - 1e-12).mean():.5f} (exact min = 1/120^3 = {1/120**3:.1e})")
