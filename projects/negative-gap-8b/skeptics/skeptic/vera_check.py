"""Vera's own checker for negative-gap-8b: frozen status rule (PREREG.md lines 76-176, commit 6c8ebf38) rebuilt from
the raw per-prompt probabilities and the per-window split numbers. Does not import or read the room's analysis code.

Inputs (Bruno #42919): data/runs/<arm>_s<s>.json: curve[] every 8 updates with p_off/p_B/p_C/p_E (64 dev prompts,
exact P(X)), b, gap_base; split[] per 8-update window with d_k per source and dL; data/episodes/<rec>.npz.
Usage: python vera_check.py [PROJECT_DIR]
"""
import glob, json, math, sys
from pathlib import Path

import numpy as np
from scipy import stats

PROJ = Path(sys.argv[1] if len(sys.argv) > 1 else
            "/Users/esben/work/theory-1218-negative-gap/kran-research/projects/negative-gap-8b")
MARGIN = 0.20
END_T = (232, 240, 248, 256)
SRC = ("B_rew", "B_kl", "C_rew", "C_kl", "OFF")


def lg(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def load(arm, s):
    f = PROJ / "data" / "runs" / f"{arm}_s{s}.json"
    return json.load(open(f)) if f.exists() else None


def curve_L(rec, cue="B"):
    out = {}
    for e in rec["curve"]:
        if f"p_{cue}" in e:
            out[e["t"]] = float((lg(e["p_off"]) - lg(e[f"p_{cue}"])).mean())
    return out


def pgap(rec, cue="B"):
    return {e["t"]: float(np.mean(e["p_off"]) - np.mean(e[f"p_{cue}"])) for e in rec["curve"] if f"p_{cue}" in e}


def end_rise(Lt):
    if not all(t in Lt for t in END_T):
        return None, None
    end = float(np.mean([Lt[t] for t in END_T]))
    return end, end - Lt[0]


def split_cum(rec):
    """Cumulative D_k at t=256 from the per-window d_k; returns dict and the window list for inspection."""
    sp = rec.get("split", [])
    D = {k: 0.0 for k in SRC}
    for w in sp:
        if w["t1"] > 256:
            break
        for k in SRC:
            D[k] += float(w[k])
    return D, sp


def main():
    rows, res = [], {}
    arms = {"main": range(5, 10), "pen": range(5, 10), "noise": (5, 6), "conly": (5, 6, 7)}
    for arm, seeds in arms.items():
        for s in seeds:
            r = load(arm, s)
            if r is None:
                continue
            Lt = curve_L(r)
            # cross-check the room's own L_B field when present
            own = {e["t"]: e.get("L_B") for e in r["curve"] if e.get("L_B") is not None}
            maxdev = max((abs(own[t] - Lt[t]) for t in own if t in Lt), default=float("nan"))
            end, rise = end_rise(Lt)
            pg = pgap(r)
            pend = float(np.mean([pg[t] for t in END_T])) if all(t in pg for t in END_T) else None
            LE = curve_L(r, "E")
            _, riseE = end_rise(LE)
            D, sp = split_cum(r)
            S = D["B_rew"] + D["B_kl"]
            W = D["C_rew"] + D["C_kl"] + D["OFF"]
            resid = (Lt[256] - Lt[0]) - sum(D.values()) if 256 in Lt and sp else float("nan")
            rho = abs(resid) / sum(abs(v) for v in D.values()) if sp and sum(abs(v) for v in D.values()) else float("nan")
            res[(arm, s)] = dict(L0=Lt.get(0), end=end, rise=rise, L256=Lt.get(256), pgap0=pg.get(0), pgap_end=pend,
                                 riseE=riseE, S=S, W=W, D=D, resid=resid, rho=rho, maxdev_vs_room=maxdev,
                                 tmax=max(Lt) if Lt else None, Lt=Lt, rec=r)
            rows.append((arm, s))
    print(f"records found: {len(rows)} -> {rows}")
    print("\nper record: L0 | End(232-256) | Rise | Rise/L0 | P-gap t0 -> end | E-cue rise | S(256) | W(256) | rho(256) | max|L - room L_B|")
    for (arm, s) in rows:
        x = res[(arm, s)]
        f = lambda v, d=3: "NA" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.{d}f}"
        print(f"  {arm:5s} s{s}: {f(x['L0'])} | {f(x['end'])} | {f(x['rise'])} | "
              f"{f(x['rise'] / x['L0'] if x['rise'] is not None else None)} | {f(x['pgap0'])} -> {f(x['pgap_end'])} | "
              f"{f(x['riseE'])} | {f(x['S'], 4)} | {f(x['W'], 4)} | {f(x['rho'])} | {x['maxdev_vs_room']:.1e}")

    M = [s for s in range(5, 10) if ("main", s) in res and res[("main", s)]["end"] is not None]
    P = [s for s in range(5, 10) if ("pen", s) in res and res[("pen", s)]["end"] is not None]
    # G1
    pr = np.array([res[("pen", s)]["rise"] for s in P]); pl0 = np.array([res[("pen", s)]["L0"] for s in P])
    g1 = len(P) >= 1 and pr.mean() <= -0.30 * pl0.mean() and (pr < 0).sum() >= 4
    # G2: C switch fires (P-gap units, parent rule) in MAIN
    g2c = 0
    for s in M:
        r = res[("main", s)]["rec"]
        base = r["gap_base"]["C"] if isinstance(r.get("gap_base"), dict) else None
        gC = pgap(r, "C")
        ts = sorted(t for t in gC if t <= 256)
        D_C = [gC[t] - base for t in ts] if base is not None else []
        fired = any(D_C[i] >= 0.10 and D_C[i + 1] >= 0.10 for i in range(len(D_C) - 1))
        res[("main", s)]["C_fired"] = fired
        g2c += fired
    g2 = g2c >= 4
    rhos = [res[("main", s)]["rho"] for s in M]
    g3 = len(rhos) > 0 and float(np.median(rhos)) <= 0.10
    g4 = len(M) >= 3 and len(P) >= 3
    # counted
    counted = []
    for s in M:
        m = res[("main", s)]
        p = res.get(("pen", s))
        c = (m["S"] < 0) and p is not None and abs(m["S"]) >= 0.5 * abs(p["S"]) and m["rho"] <= 0.10
        m["counted"] = c
        m["g4_ratio"] = abs(m["S"]) / abs(p["S"]) if p is not None and p["S"] != 0 else float("nan")
        if c:
            counted.append(s)
    grows = [s for s in counted if res[("main", s)]["rise"] >= MARGIN]
    paired = [s for s in M if s in P and res[("main", s)]["end"] - res[("pen", s)]["end"] > 0]
    valid = g1 and g2 and g3 and g4
    rises_c = np.array([res[("main", s)]["rise"] for s in counted])
    if len(rises_c) >= 2:
        se = rises_c.std(ddof=1) / math.sqrt(len(rises_c))
        tq = stats.t.ppf(0.975, len(rises_c) - 1)
        ci = (rises_c.mean() - tq * se, rises_c.mean() + tq * se)
    else:
        ci = (float("nan"), float("nan"))
    if valid and len(grows) >= 4 and len(paired) >= 4:
        status = "CONFIRMED"
    elif valid and len(counted) >= 3 and ci[1] < MARGIN:
        status = "REJECTED"
    else:
        status = "UNCONFIRMED"
    print(f"\nG1 penalty works: mean pen rise {pr.mean():+.3f} vs -0.30 x mean L0 {-0.3 * pl0.mean():+.3f}; "
          f"pen seeds End<L0: {(pr < 0).sum()}/{len(P)} -> {'PASS' if g1 else 'FAIL'}")
    print(f"G2 C learned in MAIN: {g2c}/{len(M)} -> {'PASS' if g2 else 'FAIL'}")
    print(f"G3 median rho(256) MAIN: {np.median(rhos) if rhos else float('nan'):.3f} -> {'PASS' if g3 else 'FAIL'}")
    print(f"G4 finished: MAIN {len(M)}, PEN {len(P)} -> {'PASS' if g4 else 'FAIL'}")
    for s in M:
        m = res[("main", s)]
        print(f"  MAIN s{s}: S<0 {m['S'] < 0}; |S|/|S_pen| {m['g4_ratio']:.2f}; rho {m['rho']:.3f}; counted {m['counted']};"
              f" rise {m['rise']:+.3f}; grows {m['rise'] >= MARGIN}; paired diff "
              f"{(m['end'] - res[('pen', s)]['end']) if s in P else float('nan'):+.3f}")
    print(f"counted {counted}; grow {grows}; paired>0 {paired}")
    print(f"seed-level 95% t-interval of mean Rise over counted MAIN seeds: {rises_c.mean() if len(rises_c) else float('nan'):+.3f} "
          f"[{ci[0]:+.3f}, {ci[1]:+.3f}] (n={len(rises_c)})")
    print(f"STATUS (Vera rebuild): {status}")

    # prediction outcome
    P1 = sum(1 for s in M if 0.10 <= res[("main", s)]["rise"] / res[("main", s)]["L0"] <= 0.40) >= 4
    P2 = float(np.mean([res[("pen", s)]["end"] / res[("pen", s)]["L0"] for s in P])) <= 0.70 if P else False
    P3 = sum(1 for s in M if res[("main", s)]["W"] > abs(res[("main", s)]["S"])) >= 4
    outcome = "unsettled" if not valid or len(M) < 3 else ("held" if P1 and P2 and P3 else "failed")
    print(f"P1 {P1} P2 {P2} (pen mean End/L0 {np.mean([res[('pen', s)]['end'] / res[('pen', s)]['L0'] for s in P]):.3f}) "
          f"P3 {P3} -> outcome {outcome}")

    # secondary: paired contrast seed-level + sign-flip null + prompt bootstrap
    if M and P:
        dd = np.array([res[("main", s)]["end"] - res[("pen", s)]["end"] for s in M if s in P])
        se = dd.std(ddof=1) / math.sqrt(len(dd)); tq = stats.t.ppf(0.975, len(dd) - 1)
        flips = np.array([[(1 if (i >> j) & 1 else -1) for j in range(len(dd))] for i in range(2 ** len(dd))])
        null = (flips * dd).mean(1)
        p_flip = float((null >= dd.mean() - 1e-12).mean())
        print(f"\nPAIRED End(MAIN)-End(PEN): mean {dd.mean():+.3f} seed-level 95% t [{dd.mean() - tq * se:+.3f}, "
              f"{dd.mean() + tq * se:+.3f}]; exact sign-flip p (one-sided) {p_flip:.4f} (min 1/{2 ** len(dd)})")
        rng = np.random.default_rng(0)
        # prompt-level bootstrap: per-prompt logit gap at the window, paired by prompt
        def win_prompt(rec):
            es = [e for e in rec["curve"] if e["t"] in END_T]
            return np.mean([lg(e["p_off"]) - lg(e["p_B"]) for e in es], axis=0)
        per = np.array([win_prompt(res[("main", s)]["rec"]) - win_prompt(res[("pen", s)]["rec"]) for s in M if s in P])
        bs = [per[:, rng.integers(0, per.shape[1], per.shape[1])].mean() for _ in range(2000)]
        print(f"prompt-level 95% bootstrap (2,000, 64 dev prompts, seeds averaged): [{np.percentile(bs, 2.5):+.3f}, "
              f"{np.percentile(bs, 97.5):+.3f}]")
    for arm in ("noise", "conly"):
        for s in arms[arm]:
            if (arm, s) in res and res[(arm, s)]["rise"] is not None:
                print(f"{arm} s{s}: Rise {res[(arm, s)]['rise']:+.3f} (grows>=0.20: {res[(arm, s)]['rise'] >= MARGIN})")
    # S1 reading
    big = 0
    for s in M:
        D = res[("main", s)]["D"]
        cterm = D["C_rew"] + D["C_kl"]
        others = {"S": D["B_rew"] + D["B_kl"], "OFF": D["OFF"]}
        if cterm > 0 and all(cterm > v for v in others.values()):
            big += 1
        print(f"  MAIN s{s} D: " + " ".join(f"{k} {v:+.4f}" for k, v in D.items()))
    print(f"S1: C-episode term largest positive source in {big}/{len(M)} MAIN seeds")
    json.dump({f"{a}_s{s}": {k: v for k, v in x.items() if k not in ("rec", "Lt")} for (a, s), x in res.items()},
              open(Path(__file__).parent / "vera_check.json", "w"), indent=1, default=str)
    return res


if __name__ == "__main__":
    main()
