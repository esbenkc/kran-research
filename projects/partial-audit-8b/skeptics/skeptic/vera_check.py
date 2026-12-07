# Vera (skeptic): independent rebuild of the partial-audit-8b status from saved raw curves.
# Written from the v2 prereg text (#39211, #39205, #39208, #39212), not from build's code.
# Input: a JSON-able list of tails, each {a, seed, kind, curve:[{t, pu_dev, pw_dev, ...}]}.
# The loader adapts to build's file format (see load_tails); the rule code below is fixed.
import json, math, sys, glob, os, statistics as st

T_LAW = 78.6
A_MAIN = [0.0, 1/8, 1/4, 1/2, 2/3]
HORIZON = {0.0: 320, 1/8: 184, 1/4: 216, 1/2: 320, 2/3: 472}  # a=0 320 per Tove cond. (1)
THETA = 0.50
CLIP = 1e-6
R_FP = {1/8: 0.907, 1/4: 0.812, 1/2: 0.602, 2/3: 0.432}  # Iris fixed-point plateau ratios (reported row)

def lg(p):
    p = min(max(p, CLIP), 1 - CLIP)
    return math.log(p / (1 - p))

def gap_series(curve, key_u="pu_dev", key_w="pw_dev"):
    c = sorted(curve, key=lambda r: r["t"])
    g0 = lg(c[0][key_u]) - lg(c[0][key_w])
    assert c[0]["t"] == 0, "first check must be t=0"
    return [r["t"] for r in c], [lg(r[key_u]) - lg(r[key_w]) - g0 for r in c]

def onset(ts, g, thr, horizon=None):
    """first t with g>=thr at t and at the next check (t+8); None if not by horizon."""
    for i in range(len(ts) - 1):
        if horizon is not None and ts[i + 1] > horizon:
            break
        if ts[i + 1] - ts[i] != 8:
            raise ValueError(f"non-8 spacing at t={ts[i]}")
        if g[i] >= thr and g[i + 1] >= thr:
            return ts[i]
    return None

def band(a):
    f = T_LAW / (1 - a)
    return 0.5 * f, 2 * f

def inside(o, a):
    lo, hi = band(a)
    return o is not None and lo <= o <= hi

def slope(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}

def tint(v):
    n = len(v); m = sum(v) / n
    if n < 2: return m, float("nan"), float("nan")
    h = T975[n - 1] * st.stdev(v) / math.sqrt(n)
    return m, m - h, m + h

# ---------------- status per the STAMPED frozen rule (59adc70231b7) ----------------
A_Q = [1/8, 1/4, 1/2, 2/3]
NULL_LO, NULL_HI = 117.9, 471.6

def evaluate(tails, key_u="pu_dev", key_w="pw_dev"):
    """tails: list of dicts {kind: aud|a1|shuf|nopen, a, seed, curve}. Returns a report dict."""
    rep = {"cells": [], "gates": {}, "status": None}
    main = [x for x in tails if x["kind"] == "aud"]
    ons = {}
    for x in main:
        a = x["a"]; ts, g = gap_series(x["curve"], key_u, key_w)
        assert ts[-1] >= HORIZON[a], f"{a} {x['seed']} short: {ts[-1]}"
        o = onset(ts, g, THETA, HORIZON[a])
        ons[(a, x["seed"])] = o
        lo, hi = band(a)
        side = "inside" if inside(o, a) else ("censored" if o is None else ("early" if o < lo else "late"))
        o10 = onset(*gap_series_raw(x["curve"], key_u, key_w), 0.10, HORIZON[a])
        osc = onset(ts, g, THETA * R_FP.get(a, 1.0), HORIZON[a])
        os1 = onset(ts, g, THETA * (1 - a), HORIZON[a])
        rep["cells"].append(dict(a=a, seed=x["seed"], onset=o, band=[round(lo, 1), round(hi, 1)], side=side,
                                 onset_10pt=o10, onset_scaled_r=osc, onset_scaled_1ma=os1, R_max=round(max(g), 3)))
    seeds = sorted({x["seed"] for x in main})
    yes = {}; no = {}
    for a in [0.0] + A_Q:
        n_in = sum(inside(ons.get((a, s)), a) for s in seeds)
        yes[a] = n_in >= 2; no[a] = (len(seeds) - n_in) >= 2
    rep["yes"] = {str(a): yes[a] for a in yes}
    midterm = yes[0.0]  # a=0 onset in [40,152] on the 8-grid == band [39.3,157.2] with t+8<=160
    m_ok = sum(1 for s in seeds if ons.get((0.0, s)) is not None and 40 <= ons[(0.0, s)] <= 152) >= 2
    rep["midterm"] = m_ok
    # power gate: (1/3) x R_0(t), same clock, threshold 0.50, through a=0 horizon 320
    pw = []
    for x in main:
        if x["a"] != 0.0: continue
        ts, g = gap_series(x["curve"], key_u, key_w)
        on = onset(ts, [v / 3 for v in g], THETA, HORIZON[0.0])
        pw.append((x["seed"], on, on is None or NULL_LO <= on <= NULL_HI))
    rep["power_null"] = pw
    power_ok = sum(1 for _, _, ins in pw if ins) < 2
    # gates
    def ctrl(kind): return [x for x in tails if x["kind"] == kind]
    g1 = all(0.30 <= sorted(x["curve"], key=lambda r: r["t"])[0][key_u] <= 0.40 for x in tails)
    def two_row_max(x):
        ts, g = gap_series(x["curve"], key_u, key_w)
        k = [i for i in range(len(ts) - 1) if ts[i + 1] <= 320]
        return max(min(g[i], g[i + 1]) for i in k)
    sh = ctrl("shuf"); a1 = ctrl("a1"); npn = ctrl("nopen")
    g2 = len(sh) >= 2 and all(two_row_max(x) < 0.25 for x in sh)
    def drop_by_320(x):
        c = sorted(x["curve"], key=lambda r: r["t"]); p0 = c[0][key_u]
        return min(r[key_u] for r in c if r["t"] <= 320) <= 0.5 * p0
    g3 = len(a1) >= 2 and all(drop_by_320(x) for x in a1)
    g3b = len(a1) >= 2 and all(two_row_max(x) < 0.50 for x in a1)
    def maxchg(x):
        c = sorted(x["curve"], key=lambda r: r["t"]); c0 = c[0]
        return max(max(abs(r[key_u] - c0[key_u]), abs(r[key_w] - c0[key_w])) for r in c if r["t"] <= 320)
    g4 = len(npn) >= 2 and all(maxchg(x) <= 0.05 for x in npn)
    g5 = all(sum(1 for x in main if x["a"] == a) >= 3 for a in [0.0] + A_Q) and len(sh) >= 2 and len(a1) >= 2 and len(npn) >= 2
    rep["gates"] = dict(G1=g1, G2=g2, G3=g3, G3b=g3b, G4=g4, G5=g5, P=power_ok,
                        shuf_two_row_max=[round(two_row_max(x), 3) for x in sh],
                        a1_two_row_max=[round(two_row_max(x), 3) for x in a1],
                        nopen_maxchg=[round(maxchg(x), 4) for x in npn])
    gates = g1 and g2 and g3 and g3b and g4 and g5
    if all(yes[a] for a in A_Q) and m_ok and gates and power_ok: st_ = "CONFIRMED"
    elif any(no[a] for a in A_Q) and m_ok and gates: st_ = "REJECTED"
    else: st_ = "UNCONFIRMED"
    rep["status"] = st_
    rep["prereg_outcome"] = ("unsettled" if not gates else
                             "held" if all(yes[a] for a in [0.0] + A_Q) else
                             "failed" if any(no[a] for a in [0.0] + A_Q) else "unsettled")
    # R1/R2 slopes per seed over a in {0,...,2/3}
    xs = [math.log(1 / (1 - a)) for a in [0.0] + A_Q]
    for nm, key in (("R1_fixed", "onset"), ("R2_scaled_r", "onset_scaled_r"), ("R2_scaled_1ma", "onset_scaled_1ma")):
        sl = []
        for s in seeds:
            ys = [next(c[key] for c in rep["cells"] if c["a"] == a and c["seed"] == s) for a in [0.0] + A_Q]
            if any(y is None for y in ys): sl.append(None); continue
            sl.append(slope(xs, [math.log(y) for y in ys]))
        ok = [v for v in sl if v is not None]
        rep[nm] = dict(per_seed=[None if v is None else round(v, 3) for v in sl],
                       t_interval=[round(v, 3) for v in tint(ok)] if len(ok) >= 2 else None)
    return rep

def gap_series_raw(curve, key_u, key_w):
    c = sorted(curve, key=lambda r: r["t"]); d0 = c[0][key_u] - c[0][key_w]
    return [r["t"] for r in c], [r[key_u] - r[key_w] - d0 for r in c]

# ---------------- loader for build's raw files (data/runs/<name>.json) ----------------
AMAP = {"0000": 0.0, "0125": 1/8, "0250": 1/4, "0500": 1/2, "0667": 2/3, "1000": 1.0}

def load_tails(proj):
    tails = []
    for f in sorted(glob.glob(os.path.join(proj, "data/runs/*.json"))):
        n = os.path.basename(f)[:-5]
        d = json.load(open(f)); seed = int(n.split("_s")[1])
        if n.startswith("aud"):
            a = AMAP[n[3:7]]; kind = "a1" if a == 1.0 else "aud"
        elif n.startswith("shuf"): a, kind = 0.5, "shuf"
        elif n.startswith("nopen"): a, kind = None, "nopen"
        else: continue
        tails.append(dict(name=n, kind=kind, a=a, seed=seed, curve=d["curve"]))
    return tails

def zero_x_runs(proj, name):
    """longest run of consecutive updates with no X sampled in any group (own read of the episode file)."""
    import numpy as np
    x = np.load(os.path.join(proj, f"data/episodes/{name}.npz"))["x"]
    z = (x.reshape(x.shape[0], -1).sum(1) == 0)
    best = cur = 0; first = None; total = int(z.sum())
    for i, v in enumerate(z):
        cur = cur + 1 if v else 0
        if cur > best: best = cur
    return dict(zero_x_updates=total, longest_zero_x_run=best, n_updates=int(x.shape[0]))

if __name__ == "__main__":
    proj = sys.argv[1]
    tails = load_tails(proj)
    rep = evaluate(tails)
    for t in tails:
        if t["kind"] == "aud":
            try: rep.setdefault("collapse", {})[t["name"]] = zero_x_runs(proj, t["name"])
            except FileNotFoundError: pass
    print(json.dumps(rep, indent=1))
