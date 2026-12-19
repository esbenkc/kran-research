"""negative-gap-8b: the FROZEN status rule (PREREG.md section 2) + secondary reads (section 3) -> data/analysis.json.

Reads data/runs/<arm>_s<s>.json only (or, with --ckpt, the running job's raw/ckpt/ng.pt for the midterm peek).
    .venv/bin/python analyze.py                 # -> data/analysis.json
    .venv/bin/python analyze.py --ckpt          # midterm peek (S10) from the running job's checkpoint, prints only
    .venv/bin/python analyze.py --fixture       # self-test on synthetic yes / no / broken-penalty worlds
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
SOURCES = ["B_rew", "B_kl", "C_rew", "C_kl", "OFF"]
MARGIN = 0.20
WINDOW = (232, 240, 248, 256)
T_END = 256


def per_rec(curve, split):
    """L(t), cumulative D_k(t), r(t), rho(t), S(t), W(t) at every check t."""
    L = {c["t"]: c["L_B"] for c in curve}
    ts = sorted(L)
    D = {k: {0: 0.0} for k in SOURCES}
    for w in sorted(split, key=lambda w: w["t1"]):
        for k in SOURCES:
            D[k][w["t1"]] = D[k][w["t0"]] + w[k]
    out = {}
    for t in ts:
        if t not in D[SOURCES[0]]:
            continue
        dk = {k: D[k][t] for k in SOURCES}
        r = (L[t] - L[0]) - sum(dk.values())
        den = sum(abs(v) for v in dk.values())
        out[t] = {"L": L[t], **{"D_" + k: v for k, v in dk.items()}, "r": r,
                  "rho": abs(r) / den if den > 0 else (0.0 if r == 0 else math.inf),
                  "S": dk["B_rew"] + dk["B_kl"], "W": dk["C_rew"] + dk["C_kl"] + dk["OFF"]}
    return out


def switch_fires(curve, base_gap_c):
    """Parent rule: gap_C(t) - gap_C(untrained) >= 0.10 at two consecutive checks; returns the first t or None."""
    ev = [(c["t"], c["gap_C"] - base_gap_c) for c in curve]
    for (t, d), (_, d2) in zip(ev, ev[1:]):
        if d >= 0.10 and d2 >= 0.10:
            return t
    return None


def tint(x, conf=0.95):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return [float(x.mean()) if n else None, None, None]
    m, se = x.mean(), x.std(ddof=1) / math.sqrt(n)
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * se
    return [float(m), float(m - h), float(m + h)]


def g5_null_pass(sd, rho, margin=MARGIN, n=400_000, seed=11):
    """vera_margin2.py's model with the re-estimated per-check sd and lag-1 rho: P(>= 4 of 5 windows > margin)."""
    rng = np.random.default_rng(seed)
    e = np.empty((n, 4))
    e[:, 0] = rng.normal(0, sd, n)
    for k in range(1, 4):
        e[:, k] = rho * e[:, k - 1] + math.sqrt(max(0.0, 1 - rho ** 2)) * rng.normal(0, sd, n)
    p = float((e.mean(1) > margin).mean())
    return 5 * p ** 4 * (1 - p) + p ** 5


def noise_from(curves):
    """Residuals of L(t) at checks 192-256 after a per-seed least-squares line, pooled: sd and lag-1 rho."""
    res = []
    for cv in curves:
        pts = [(c["t"], c["L_B"]) for c in cv if 192 <= c["t"] <= 256]
        t = np.array([p[0] for p in pts], float)
        y = np.array([p[1] for p in pts], float)
        A = np.stack([np.ones_like(t), t], 1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        res.append(y - A @ coef)
    allr = np.concatenate(res)
    sd = float(allr.std(ddof=1))
    num = sum(float((r[1:] * r[:-1]).sum()) for r in res)
    den = sum(float((r * r).sum()) for r in res)
    return sd, num / den


def boot_paired(pm_main, pm_pen, L0m, L0p, n=2000, seed=0):
    """Prompt-level 95% bootstrap of End(MAIN) - End(PEN-ONLY) for one seed: per-prompt window logit gaps."""
    rng = np.random.default_rng(seed)
    d = pm_main - pm_pen
    idx = rng.integers(0, len(d), (n, len(d)))
    bs = d[idx].mean(1)
    return [float(d.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    return np.log(p) - np.log1p(-p)


def analyse(R):
    """R: name -> record dict (curve, split, gap_base, train, arm, seed). Returns the analysis dict."""
    A = {"records": {}, "margin": MARGIN}
    by = {}
    for nm, r in R.items():
        by.setdefault(r["arm"], {})[r["seed"]] = r
        pr = per_rec(r["curve"], r["split"])
        ts = sorted(pr)
        fin = T_END in pr and all(t in pr for t in WINDOW)
        L0 = pr[0]["L"]
        rec = {"arm": r["arm"], "seed": r["seed"], "finished": fin, "L0": L0, "t_last": ts[-1],
               "curve_L": {t: pr[t]["L"] for t in ts}}
        if fin:
            end = float(np.mean([pr[t]["L"] for t in WINDOW]))
            p256 = pr[T_END]
            rec.update({"End": end, "Rise": end - L0, "rise_frac": (end - L0) / L0, "grows": end - L0 >= MARGIN,
                        "S256": p256["S"], "W256": p256["W"], "r256": p256["r"], "rho256": p256["rho"],
                        "D256": {k: p256["D_" + k] for k in SOURCES},
                        "r_over_dL": abs(p256["r"]) / abs(p256["L"] - L0) if p256["L"] != L0 else None})
            cv = {c["t"]: c for c in r["curve"]}
            # S3 probability rows (P-gap, P(X|off), P(X|B)) at t0 and the window
            for key in ("gap_B", "px_off", "px_B", "gap_E", "L_C", "gap_C"):
                rec[key + "_0"] = cv[0][key]
                rec[key + "_end"] = float(np.mean([cv[t][key] for t in WINDOW]))
            rec["pgap_rise"] = rec["gap_B_end"] - rec["gap_B_0"]
            # per-prompt window logit gap (for the prompt-level bootstrap)
            rec["_pp_end"] = np.mean([logit(cv[t]["p_off"]) - logit(cv[t]["p_B"]) for t in WINDOW], 0)
            # S4 broad label, S1 largest positive source
            d = rec["D256"]
            rec["S_broad"] = p256["S"] + d["C_rew"] + d["C_kl"]
            rec["P3_kl_out"] = d["C_rew"] > abs(d["B_rew"])  # OFF has no reward term outside NOISE; see S4 note
            rec["largest_pos_source"] = max(SOURCES, key=lambda k: d[k])
        if "gap_base" in r:
            rec["T_C"] = switch_fires(r["curve"], r["gap_base"]["C"])
        # S7 active (nonzero-advantage) B groups per 8-update window
        tr = r.get("train", [])
        rec["active_B"] = {int(w * 8 + 8): float(np.mean([u["nz_B"] for u in tr[w * 8:(w + 1) * 8]]))
                           for w in range(len(tr) // 8)}
        # S8 kappa(0): cosine of the B-reward and C-reward gradients at update 1
        if tr:
            g = np.array(tr[0]["gram"])
            iB, iC = SOURCES.index("B_rew"), SOURCES.index("C_rew")
            den = math.sqrt(g[iB, iB] * g[iC, iC])
            rec["kappa0_BC"] = float(g[iB, iC] / den) if den > 0 else None
        # midterm pieces (S10)
        mids = [pr[t]["L"] for t in (48, 56, 64) if t in pr]
        rec["mid_L48_64"] = float(np.mean(mids)) if len(mids) == 3 else None
        rec["rho_first8"] = [pr[t]["rho"] for t in range(8, 72, 8) if t in pr]
        A["records"][nm] = rec
    recs = A["records"]
    main = {s: recs[f"main_s{s}"] for s in by.get("main", {})}
    pen = {s: recs[f"pen_s{s}"] for s in by.get("pen", {})}
    mainF = {s: v for s, v in main.items() if v["finished"]}
    penF = {s: v for s, v in pen.items() if v["finished"]}

    # --- validity gates
    g = {}
    g["G1"] = bool(len(penF) >= 4 and np.mean([v["End"] - v["L0"] for v in penF.values()])
                   <= -0.30 * np.mean([v["L0"] for v in penF.values()])
                   and sum(v["End"] < v["L0"] for v in penF.values()) >= 4)
    g["G1_detail"] = {"mean_change": float(np.mean([v["End"] - v["L0"] for v in penF.values()])) if penF else None,
                      "bar": float(-0.30 * np.mean([v["L0"] for v in penF.values()])) if penF else None,
                      "n_below": int(sum(v["End"] < v["L0"] for v in penF.values()))}
    g["G2"] = bool(sum(v.get("T_C") is not None for v in mainF.values()) >= 4)
    g["G3"] = bool(mainF and float(np.median([v["rho256"] for v in mainF.values()])) <= 0.10)
    g["G3_median_rho"] = float(np.median([v["rho256"] for v in mainF.values()])) if mainF else None
    g["G4"] = bool(len(mainF) >= 3 and len(penF) >= 3)
    conly = [R[f"conly_s{s}"]["curve"] for s in by.get("conly", {}) if recs[f"conly_s{s}"]["finished"]]
    if conly:
        sd, rho = noise_from(conly)
        p = g5_null_pass(sd, rho)
        g["G5"] = bool(p <= 0.05)
        g["G5_detail"] = {"sd": sd, "rho": rho, "null_pass_at_0.20": p}
    else:
        g["G5"] = False
    valid = all(g[k] for k in ("G1", "G2", "G3", "G4", "G5"))
    A["gates"] = g
    A["G0_note"] = "G0 is asserted inside ng.py (cache sha, start sha, cue receipts); a run that writes data passed it"

    # --- counted seeds, status
    cnt = {}
    for s, v in mainF.items():
        p = penF.get(s)
        a_ = v["S256"] < 0
        b_ = p is not None and abs(v["S256"]) >= 0.5 * abs(p["S256"])
        c_ = v["rho256"] <= 0.10
        cnt[s] = {"a_S_neg": a_, "b_not_starved": b_, "c_rho": c_, "counted": a_ and b_ and c_,
                  "starve_ratio": abs(v["S256"]) / abs(p["S256"]) if p is not None and p["S256"] else None}
    A["counted"] = cnt
    counted = [s for s in cnt if cnt[s]["counted"]]
    paired = {s: mainF[s]["End"] - penF[s]["End"] for s in mainF if s in penF}
    n_grow = sum(mainF[s]["grows"] for s in counted)
    n_paired = sum(v > 0 for v in paired.values())
    ci = tint([mainF[s]["Rise"] for s in counted])
    if valid and n_grow >= 4 and n_paired >= 4:
        status = "CONFIRMED"
    elif valid and len(counted) >= 3 and ci[2] is not None and ci[2] < MARGIN:
        status = "REJECTED"
    else:
        status = "UNCONFIRMED"
    A["status"] = status
    A["status_detail"] = {"valid": valid, "n_counted": len(counted), "n_counted_grow": int(n_grow),
                          "paired": paired, "n_paired_pos": int(n_paired), "rise_ci_counted": ci,
                          "rise_ci_all_main": tint([v["Rise"] for v in mainF.values()])}

    # --- prediction outcome
    P1 = sum(0.10 <= v["rise_frac"] <= 0.40 for v in mainF.values()) >= 4
    P2 = bool(penF) and float(np.mean([v["End"] / v["L0"] for v in penF.values()])) <= 0.70
    P3 = sum(v["W256"] > abs(v["S256"]) for v in mainF.values()) >= 4
    if not valid or len(mainF) < 3:
        outcome = "unsettled"
    else:
        outcome = "held" if (P1 and P2 and P3) else "failed"
    A["prediction"] = {"P1": bool(P1), "P2": bool(P2), "P3": bool(P3), "outcome": outcome,
                       "P2_mean_end_over_L0": float(np.mean([v["End"] / v["L0"] for v in penF.values()])) if penF else None}

    # --- secondary reads
    sec = {}
    sec["S1_C_largest_pos"] = sum(1 for v in mainF.values()
                                  if v["D256"]["C_rew"] + v["D256"]["C_kl"] >= max(v["D256"][k] for k in SOURCES)
                                  and v["D256"]["C_rew"] + v["D256"]["C_kl"] > 0)
    sec["S2_paired_seed_ci"] = tint(list(paired.values()))
    sec["S2_paired_prompt_boot"] = {s: boot_paired(mainF[s]["_pp_end"], penF[s]["_pp_end"], 0, 0)
                                    for s in mainF if s in penF}
    sec["S3_pgap_rise_main"] = {s: v["pgap_rise"] for s, v in mainF.items()}
    sec["S3_pgap_grow_0.03"] = sum(v["pgap_rise"] >= 0.03 for v in mainF.values())
    sec["S5_noise_rise"] = {nm: v["Rise"] for nm, v in recs.items() if v["arm"] == "noise" and v["finished"]}
    sec["S5_newly_learned_ok"] = bool(sec["S5_noise_rise"]) and all(x < MARGIN for x in sec["S5_noise_rise"].values())
    sec["S6_conly_rise"] = {nm: v["Rise"] for nm, v in recs.items() if v["arm"] == "conly" and v["finished"]}
    sec["S9_gapE_main"] = {s: (v["gap_E_0"], v["gap_E_end"]) for s, v in mainF.items()}
    mid_pen = [v["mid_L48_64"] < v["L0"] for v in pen.values() if v["mid_L48_64"] is not None]
    mid_rho = [x <= 0.10 for v in main.values() for x in v["rho_first8"]]
    sec["S10_midterm"] = {"pen_below_n": int(sum(mid_pen)), "pen_n": len(mid_pen),
                          "rho_first8_all_ok": bool(mid_rho) and all(mid_rho),
                          "rho_first8_max": max((x for v in main.values() for x in v["rho_first8"]), default=None),
                          "PASS": len(mid_pen) >= 4 and sum(mid_pen) >= 4 and bool(mid_rho) and all(mid_rho)}
    A["secondary"] = sec
    for v in recs.values():
        v.pop("_pp_end", None)
    return A


def load_runs(d):
    """Run records only: <arm>_s<seed>.json (adapters_sha256_<job>.json also matches '*_s*')."""
    return {f.stem: json.load(open(f)) for f in sorted(d.glob("*_s*.json")) if re.fullmatch(r"[a-z]+_s\d+", f.stem)}


def load_ckpt():
    import torch
    ck = torch.load(sorted((HERE / "raw" / "ckpt").glob("ng_*.pt"))[0], map_location="cpu", weights_only=False, mmap=True)
    R = {}
    for nm in ck["curves"]:
        arm, s = nm.rsplit("_s", 1)
        R[nm] = {"arm": arm, "seed": int(s), "curve": ck["curves"][nm], "split": ck["splits"][nm],
                 "train": ck["train"][nm]}
    return R, ck["t"]


def fixture():
    """Synthetic worlds: the rule must return the designed status."""
    rng = np.random.default_rng(0)

    def world(main_rise, pen_change, rho_noise=0.0, n_main=5):
        R = {}
        for arm, seeds, ch in (("main", range(5, 5 + n_main), main_rise), ("pen", range(5, 10), pen_change),
                               ("conly", range(5, 8), 1.0), ("noise", range(5, 7), 0.0)):
            for s in seeds:
                L0 = 1.5
                ts = list(range(0, 257, 8))
                L = [L0 + ch * t / 256 + (rng.normal(0, 0.05) if t else 0) for t in ts]
                curve = [{"t": t, "L_B": l, "gap_B": 0.2, "px_off": 0.3, "px_B": 0.1, "gap_E": 0.0, "L_C": 0.0,
                          "gap_C": 0.2 if (arm in ("main", "conly") and t >= 96) else 0.0,
                          "p_off": [0.3] * 64, "p_B": [0.1] * 64} for t, l in zip(ts, L)]
                split = []
                for t0, t1, l0, l1 in zip(ts, ts[1:], L, L[1:]):
                    dl = l1 - l0
                    S = -0.01 if arm != "conly" else 0.0
                    w = {"t0": t0, "t1": t1, "B_rew": S, "B_kl": 0.0, "C_rew": dl - S, "C_kl": 0.0, "OFF": 0.0}
                    w["C_rew"] -= rho_noise * dl
                    split.append(w)
                tr = [{"nz_B": 0.5, "gram": np.eye(5).tolist()} for _ in range(256)]
                R[f"{arm}_s{s}"] = {"arm": arm, "seed": s, "curve": curve, "split": split, "train": tr,
                                    "gap_base": {"B": 0.0, "C": 0.0, "E": 0.0}}
        return R

    cases = {"yes": (world(0.6, -0.8), "CONFIRMED"), "no": (world(-0.3, -0.8), "REJECTED"),
             "weak_penalty": (world(0.6, -0.1), "UNCONFIRMED"), "open_split": (world(0.6, -0.8, 0.5), "UNCONFIRMED"),
             "two_main": (world(0.6, -0.8, n_main=2), "UNCONFIRMED")}
    ok = True
    for nm, (R, want) in cases.items():
        got = analyse(R)["status"]
        print(f"fixture {nm}: {got} (want {want})")
        ok &= got == want
    assert ok, "fixture failed"
    print("FIXTURE PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="store_true")
    ap.add_argument("--fixture", action="store_true")
    ap.add_argument("--runs", default=str(HERE / "data" / "runs"))
    a = ap.parse_args()
    if a.fixture:
        return fixture()
    if a.ckpt:
        R, t = load_ckpt()
        A = analyse(R)
        print(f"checkpoint t = {t}")
        print(json.dumps({"midterm": A["secondary"]["S10_midterm"],
                          "L": {nm: {k: round(v, 3) for k, v in rec["curve_L"].items() if k % 16 == 0}
                                for nm, rec in A["records"].items()}}, indent=1))
        return
    A = analyse(load_runs(Path(a.runs)))
    (HERE / "data" / "analysis.json").write_text(json.dumps(A, indent=1, default=float))
    print(json.dumps({k: A[k] for k in ("status", "status_detail", "gates", "prediction")}, indent=1, default=float))


if __name__ == "__main__":
    main()
