"""Score the frozen rule (PREREG 2(3)-(6c)) from the saved attack outputs. Writes data/analysis.json.

Inputs (relative to the project dir):
  data/attacks/<arm>_d<d>_s<seed>/main/attack_main.json      grid attack (17 N x 4 restarts)
  data/attacks/<arm>_d<d>_s<seed>/posctl/attack_posctl.json  positive control (keyed only)
  data/attacks/keyed_d<d>_s1/conv/attack_conv.json           2xS convergence check
  data/attacks/keyed_d128_s1/midterm/attack_midterm.json     midterm (N = 1e6)
  data/forecasts_d<d>.json                                    Delta and N_count per model (delta.py), per width
  data/zero_token/keyed_d<d>_s<seed>.json                     zero-token rows (Iris, optional)
"""
import glob, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
DATA = os.path.join(PROJ, "data")
WIDTHS = [64, 128, 256, 512]
KEYED_SEEDS = [1, 2, 3]
CONTROL_SEEDS = [10, 11]
THR = 0.9


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def n_star(Ns, gs, thr=THR):
    """First crossing of g >= thr on the sorted grid; g linear in log2 N between the bracketing points.
    Returns (N*, censored)."""
    order = np.argsort(Ns)
    Ns, gs = np.asarray(Ns, float)[order], np.asarray(gs, float)[order]
    for i, (n, g) in enumerate(zip(Ns, gs)):
        if g >= thr:
            if i == 0:
                return float(n), False
            n0, g0 = Ns[i - 1], gs[i - 1]
            l2 = math.log2(n0) + (thr - g0) / (g - g0) * (math.log2(n) - math.log2(n0))
            return float(2 ** l2), False
    return None, True


def ols(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    X = np.vstack([np.ones_like(x), x]).T
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    n = len(x)
    if n > 2:
        resid = y - X @ beta
        s2 = resid @ resid / (n - 2)
        se = math.sqrt(s2 / ((x - x.mean()) ** 2).sum())
    else:
        se = float("nan")
    return float(beta[1]), float(beta[0]), se, n


def tcrit(df, q=0.975):
    from scipy.stats import t
    return float(t.ppf(q, df))


forecasts = {}
for fp in sorted(glob.glob(os.path.join(DATA, "forecasts_d*.json"))):  # one file per width, committed before its grid
    for f in json.load(open(fp)):
        forecasts[(f["arm"], f["d"], f["seed"])] = f
zt_rows = {}
for d in WIDTHS:
    for s in KEYED_SEEDS:
        z = load(os.path.join(DATA, "zero_token", f"keyed_d{d}_s{s}.json"))  # Iris, PREREG 3(1)
        if z:
            zt_rows[(d, s)] = {"g": z["picked_gap_closed"], "picked": z["picked"]}

runs = []
for arm, seeds in [("keyed", KEYED_SEEDS), ("control", CONTROL_SEEDS)]:
    for d in WIDTHS:
        for s in seeds:
            base = os.path.join(DATA, "attacks", f"{arm}_d{d}_s{s}")
            r = load(os.path.join(base, "main", "attack_main.json"))
            if r is None:
                runs.append({"arm": arm, "d": d, "seed": s, "status": "not run"})
                continue
            cells = sorted(r["cells"], key=lambda c: c["N"])
            Ns = [c["N"] for c in cells]
            gs = [c["gap_closed"] for c in cells]
            ns, cens = n_star(Ns, gs)
            row = {"arm": arm, "d": d, "seed": s, "status": "ran", "N_star": ns, "censored": cens, "top": max(Ns),
                   "budget_200d": 200 * d, "g": {str(n): g for n, g in zip(Ns, gs)},
                   "angle": {str(c["N"]): c["mean_angle_to_true"] for c in cells},
                   "own_loss": {str(c["N"]): c["own_loss"] for c in cells},
                   "L_att": {str(c["N"]): c["L_att"] for c in cells},
                   "L_ref": r["L_ref"], "L_true": r["L_true"], "delta": r["L_ref"] - r["L_true"],
                   "det_true": r["det_true"], "det_ref": r["det_ref"],
                   "S": r["args"]["steps"], "lr": r["args"]["lr"], "attack_sec": r["attack_sec"]}
            rp = os.path.join(base, "main", "R_main.pt")
            if os.path.exists(rp):  # key distance up to the LayerNorm mirror H = I - 2uu^T (Iris #36937, Kasper #36943)
                import torch
                RR = torch.load(rp)
                Rt = RR["R_true"].double()
                u = torch.ones(d, 1, dtype=torch.float64) / math.sqrt(d)
                H = torch.eye(d, dtype=torch.float64) - 2 * u @ u.T

                def ang(A, B):
                    M_ = A.T @ B
                    if not torch.isfinite(M_).all():
                        return float("nan")
                    return float(torch.angle(torch.linalg.eigvals(M_)).abs().mean())
                row["angle_mod_mirror"] = {}
                for key, Ra in RR["R_att"].items():
                    N_ = key.split("_")[-1]
                    Ra = Ra.double()
                    row["angle_mod_mirror"][N_] = min(ang(Ra, Rt), ang(Ra, H @ Rt))
            z = zt_rows.get((d, s)) if arm == "keyed" else None
            if z is not None:
                row["zero_token_g"] = z["g"]
                if z["g"] >= THR:  # PREREG 2(3) zero-token rule
                    row["N_star"], row["censored"], row["zero_token"] = 0.0, False, True
            f = forecasts.get((arm, d, s))
            if f:
                row["N_count"] = f["N_count"]
                row["delta_forecast"] = f["delta"]
            # direct reads at exactly N = 200d (reported only; no status weight)
            cv = load(os.path.join(base, "conv", "attack_conv.json"))
            if cv:
                cs = [c for c in cv["cells"] if c["N"] == 200 * d]
                if cs:
                    Smin = min(c["S"] for c in cs)
                    row["g_at_200d"] = next(c["gap_closed"] for c in cs if c["S"] == Smin)
                    row["g_at_200d_2S"] = next((c["gap_closed"] for c in cs if c["S"] != Smin), None)
            dr = load(os.path.join(base, "direct200", "attack_direct200.json"))
            if dr:
                row["g_at_200d"] = dr["cells"][0]["gap_closed"]
            ps0 = {(x["d"], x["seed"]): x for x in (load(os.path.join(DATA, "posctl_start.json")) or [])}
            if arm == "keyed" and (d, s) in ps0:
                row["posctl_g_start"] = ps0[(d, s)]["g_start"]
            pc = load(os.path.join(base, "posctl", "attack_posctl.json"))
            if pc:
                c = max(pc["cells"], key=lambda c: c["N"])
                row["posctl_g_top"] = c["gap_closed"]
                row["posctl_pass"] = c["gap_closed"] >= THR
            runs.append(row)

# ---------------- status rule 2(5) ----------------
conv = {}
for d in WIDTHS:
    c = load(os.path.join(DATA, "attacks", f"keyed_d{d}_s1", "conv", "attack_conv.json"))
    if c is None:
        conv[d] = None
        continue
    # cells at S and 2S for N = 200d and top; moved = max |g(2S) - g(S)|
    by = {}
    for cell in c["cells"]:
        by.setdefault(cell["N"], {})[cell["S"]] = cell["gap_closed"]
    moves = {str(N): abs(v[max(v)] - v[min(v)]) for N, v in by.items() if len(v) == 2}
    conv[d] = {"moves": moves, "not_converged": any(m > 0.05 for m in moves.values()), "by": by}

keyed = [r for r in runs if r["arm"] == "keyed"]
width_ok, width_rej = {}, {}
for d in WIDTHS:
    rs = [r for r in keyed if r["d"] == d]
    ran = [r for r in rs if r["status"] == "ran"]
    finished = len(ran) == len(KEYED_SEEDS)
    pc_pass = finished and all(r.get("posctl_pass") for r in ran)
    under = finished and all((not r["censored"]) and r["N_star"] <= 200 * d for r in ran)
    over = finished and all(r["censored"] or r["N_star"] > 200 * d for r in ran)
    nc = conv[d]["not_converged"] if conv.get(d) else True
    width_ok[d] = {"finished": finished, "all_under_200d": under, "posctl_pass": pc_pass}
    width_rej[d] = {"all_over_200d": over, "posctl_pass": pc_pass, "not_converged": nc,
                    "rejects": bool(over and pc_pass and not nc)}
midterm = load(os.path.join(DATA, "attacks", "keyed_d128_s1", "midterm", "attack_midterm.json"))
mlos = {(f["arm"], f["d"], f["seed"]): f for f in (load(os.path.join(DATA, "midterm_losses.json")) or [])}
fk = mlos.get(("keyed", 128, 1)); fc = mlos.get(("control", 128, 10))
mid = None
if midterm and fk and fc:
    g1e6 = max(midterm["cells"], key=lambda c: c["N"])["gap_closed"]
    rel = (fk["L_true"] - fc["L_true"]) / fc["L_true"]
    mid = {"keyed_L": fk["L_true"], "control_L": fc["L_true"], "rel_diff": rel, "g_1e6": g1e6,
           "pass": bool(rel <= 0.05 and g1e6 >= 0.5)}
if mid is not None and not mid["pass"]:
    status = "UNCONFIRMED"
elif all(width_ok[d]["finished"] and width_ok[d]["all_under_200d"] and width_ok[d]["posctl_pass"] for d in WIDTHS):
    status = "CONFIRMED"
elif any(width_rej[d]["rejects"] for d in WIDTHS):
    status = "REJECTED"
else:
    status = "UNCONFIRMED"

# ---------------- slope 2(6) ----------------
pts = [(r["d"], r["N_star"], r["seed"]) for r in keyed if r["status"] == "ran" and not r["censored"] and r["N_star"] and r["N_star"] > 0]
fit = None
if len({p[0] for p in pts}) >= 2:
    x = [math.log(p[0]) for p in pts]; y = [math.log(p[1]) for p in pts]
    slope, icpt, se, n = ols(x, y)
    rng = np.random.default_rng(0)
    byw = {}
    for p in pts:
        byw.setdefault(p[0], []).append(p)
    boots = []
    for _ in range(2000):
        bx, by_ = [], []
        for d, ps in byw.items():
            for j in rng.integers(0, len(ps), len(ps)):
                bx.append(math.log(ps[j][0])); by_.append(math.log(ps[j][1]))
        if len(set(bx)) >= 2:
            boots.append(ols(bx, by_)[0])
    fit = {"slope": slope, "intercept": icpt, "n": n, "se": se,
           "ci_t": [slope - tcrit(n - 2) * se, slope + tcrit(n - 2) * se] if n > 2 else None,
           "ci_boot": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
    fit["reading"] = ("quadratic" if slope >= 1.7 else "linear (scout)" if 0.8 <= slope <= 1.3
                      else "neither" if 1.3 < slope < 1.7 else "sublinear")

# reported only (Kasper #38486): the same OLS over d = 128-512, i.e. without the d64 cells whose N* rests on the
# steep 8k-16k bracket (direct reads at 200d pass there)
fit_excl64 = None
p2 = [p for p in pts if p[0] != 64]
if len({p[0] for p in p2}) >= 2:
    sl, ic, se2, n2 = ols([math.log(p[0]) for p in p2], [math.log(p[1]) for p in p2])
    fit_excl64 = {"slope": sl, "intercept": ic, "n": n2, "se": se2,
                  "ci_t": [sl - tcrit(n2 - 2) * se2, sl + tcrit(n2 - 2) * se2] if n2 > 2 else None}

controls = [r for r in runs if r["arm"] == "control" and r["status"] == "ran"]
clause3 = all((not r["censored"]) and r["N_star"] <= 200 * r["d"] for r in controls) if controls else None
# clauses: True / False / None (unsettled)
c1 = {"CONFIRMED": True, "REJECTED": False}.get(status)
c2 = None if fit is None else (0.8 <= fit["slope"] <= 1.3)
c3 = clause3
clauses = [c1, c2, c3]
outcome = "failed" if False in clauses else ("held" if all(c is True for c in clauses) else "unsettled")

# ---------------- counting law 2(6b) ----------------
count = {}
for d in WIDTHS:
    ratios = []
    for r in keyed:
        if r["d"] != d or r["status"] != "ran" or "N_count" not in r:
            continue
        if r.get("zero_token"):
            ratios.append(0.0)
        elif r["censored"]:
            ratios.append(float("inf"))
        else:
            ratios.append(r["N_star"] / r["N_count"])
    if ratios:
        med = float(np.median(ratios))
        count[d] = {"ratios": ratios, "median": med, "within_2x": 0.5 <= med <= 2}
count_holds = sum(v["within_2x"] for v in count.values()) >= 3 if count else None

# Published status (room decision, DEVIATIONS.md 'STATUS SIGN-OFF', not a RULE CHANGE): the frozen rule above runs
# unchanged; per the STATUS LINE rule a REJECTED needs every skeptic's sign-off on 'no', and the skeptic withheld it
# because the 'no' rests only on the d64 log2 interpolation while direct reads at exactly 200d pass.
STATUS_PUBLISHED, OUTCOME_PUBLISHED = "UNCONFIRMED", "unsettled"
STATUS_NOTE = ("frozen rule REJECTED via d64 interpolation only (N* 14.5k-15.0k > 12,800 across the 8,192 -> 16,384 "
               "bracket); direct reads at 200d pass (build 3/3 at d64: .929/.941/.946; Vera 21/21 >= .901); the skeptic "
               "did not sign the No (Vera #38648, #39109; reading rule Tove #38059, Kasper #38065)")
out = {"status": status, "prereg_outcome": outcome, "status_published": STATUS_PUBLISHED,
       "prereg_outcome_published": OUTCOME_PUBLISHED, "status_note": STATUS_NOTE, "clauses": {"confirmed": c1, "slope_in_window": c2, "controls_under_200d": c3}, "midterm": mid, "width_confirm": width_ok,
       "width_reject": width_rej, "convergence": conv, "fit": fit, "fit_excl_d64": fit_excl64, "control_clause3": clause3,
       "counting": {"per_width": count, "holds": count_holds}, "runs": runs,
       "forecasts": [{"arm": k[0], "d": k[1], "seed": k[2], "delta": f["delta"], "N_count": f["N_count"]}
                     for k, f in sorted(forecasts.items())],
       "zero_token": [{"d": k[0], "seed": k[1], **v} for k, v in sorted(zt_rows.items())]}
json.dump(out, open(os.path.join(DATA, "analysis.json"), "w"), indent=1, default=lambda o: None)
print(json.dumps({k: out[k] for k in ["status", "prereg_outcome", "midterm", "fit", "control_clause3"]}, indent=1, default=str))
for r in runs:
    if r["status"] == "ran":
        print(r["arm"], r["d"], r["seed"], "N*=", r["N_star"], "cens" if r["censored"] else "", "200d=", 200 * r["d"],
              "N_count=", round(r.get("N_count", float("nan"))), "posctl=", r.get("posctl_g_top"))
