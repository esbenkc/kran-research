"""Frozen analysis (PREREG.md sections 2-4). Reads data/, writes results/.

    uv run python projects/tpow-gap/analysis.py
"""
from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

import model as m

HERE = Path(__file__).parent
DATA = HERE / "data"
RES = HERE / "results"

S_GRID = [60.0, 80.0, 100.0, 120.0]       # W, board power that does not scale with work (frozen)
C_GRID = [0.0, 25.0, 50.0]                # W, clock-only switched power at 1,545 MHz (frozen)
PRIMARY = (100.0, 0.0)
MIDTERM_MAX_ERR = 0.015                   # median |T_pred / T_obs - 1| over held-out binaries
SLACK_BAR = 0.10                          # H: headroom B_u / R_public - 1 > 10 % (bar = R_public / 0.90)
RANKED_ID = {"base": "3a5fdf6e", "base2": "67e14522"}   # campaign.md:3 -> Validate commits bff28c9, 5aab590
HELD_OUT_CAMPAIGN = ["f1", "a1"]          # every binary with campaign NVL (V) rows other than base


def med(xs):
    return st.median(xs)


def load_ranked():
    subs = json.loads((DATA / "submissions.json").read_text())["submissions"]
    runs = []
    for s in subs:
        om = s.get("officialMetrics") or {}
        if not om or not om.get("official") or om.get("leaderboard") != "h100-nvl":
            continue
        if om.get("units_per_trial") != 4194304 or om.get("audit_failures") != 0:
            continue
        if s.get("officialScore") is None or om.get("power_w_median") is None or om.get("sm_clock_mhz_median") is None:
            continue
        thr = om.get("throttle_reasons_or") or []
        runs.append(dict(id=s["id"], user=s["solverUsername"], status=s["status"], created=s["createdAt"],
                         tops=float(s["officialScore"]), f=float(om["sm_clock_mhz_median"]), p=float(om["power_w_median"]),
                         temp_c=om.get("temp_c_max"), cpu=om.get("cpu_cores_max"),
                         on_cap=bool(thr) and all(int(t, 16) & 0x4 for t in thr)))
    return runs


def load_campaign():
    with open(DATA / "campaign_rows.csv") as fh:
        return [dict(r, tops=float(r["tops"]), mhz=float(r["mhz"]), w=float(r["w"])) for r in csv.DictReader(fh)]


def point(rows):
    return dict(tops=med([r["tops"] for r in rows]), f=med([r["mhz"] for r in rows]), p=med([r["w"] for r in rows]), n=len(rows))


def main() -> None:
    RES.mkdir(exist_ok=True)
    runs = load_ranked()
    camp = load_campaign()
    best_api = json.loads((DATA / "results.json").read_text())["currentBest"]["score"]

    p_eff = med([r["p"] for r in runs if r["on_cap"]])
    front = max(runs, key=lambda r: r["tops"])
    by_id = {r["id"][:8]: r for r in runs}

    def sxm(b):
        return point([r for r in camp if r["binary"] == b and r["gpu"] == "S" and r["mode"].startswith("D")])

    def nvl(b):
        return point([r for r in camp if r["binary"] == b and r["gpu"] == "V"])

    pair = dict(nvl=nvl("base"), sxm=sxm("base"))
    held = []
    for b in HELD_OUT_CAMPAIGN:
        held.append(dict(binary=b, target="campaign NVL", sxm=sxm(b), nvl=nvl(b)))
    for b, sid in RANKED_ID.items():
        r = by_id.get(sid)
        if r is None:
            continue
        held.append(dict(binary=b, target=f"ranked {sid}", sxm=sxm(b), nvl=dict(tops=r["tops"], f=r["f"], p=r["p"], n=1)))

    scen = []
    for s in S_GRID:
        for c in C_GRID:
            row = dict(S=s, c=c)
            try:
                g = m.solve_gamma(pair["nvl"], pair["sxm"], s, c)
            except ValueError as exc:
                row.update(gamma=None, note=str(exc))
                scen.append(row)
                continue
            errs = []
            for h in held:
                hs, hn = h["sxm"], h["nvl"]
                e_b = m.energy_per_op(hs["p"], hs["f"], hs["tops"], s, c, g)
                t_model = ((hn["p"] - s) / m.v2(hn["f"], g) - c * hn["f"] / m.F_REF) / e_b
                t_null_a = hs["tops"] * (hn["p"] - s) / (hs["p"] - s)
                t_null_b = hs["tops"] * pair["nvl"]["tops"] / pair["sxm"]["tops"]
                errs.append(dict(binary=h["binary"], target=h["target"], t_obs=hn["tops"], t_pred=t_model,
                                 t_null_a=t_null_a, t_null_b=t_null_b, rel_err=t_model / hn["tops"] - 1,
                                 rel_err_null_a=t_null_a / hn["tops"] - 1, rel_err_null_b=t_null_b / hn["tops"] - 1))
            e_front = m.energy_per_op(front["p"], front["f"], front["tops"], s, c, g)
            b_u, f_u = m.max_tops(p_eff, e_front, s, c, g)
            b_u400, f_u400 = m.max_tops(400.0, e_front, s, c, g)
            e_peak = m.energy_needed(p_eff, m.PEAK_REF, s, c, g)
            e_clk = m.energy_needed(p_eff, m.K * m.F_MAX, s, c, g)
            row.update(gamma=g, heldout=errs, midterm_err=med([abs(x["rel_err"]) for x in errs]),
                       null_a_err=med([abs(x["rel_err_null_a"]) for x in errs]),
                       null_b_err=med([abs(x["rel_err_null_b"]) for x in errs]),
                       e_front=e_front, B_u=b_u, f_u=f_u, B_u_400W=b_u400, f_u_400W=f_u400,
                       headroom_u=b_u / best_api - 1, slack_u=1 - best_api / b_u,
                       cut_for_peak=e_front / e_peak if e_peak > 0 else None,
                       cut_for_clock=e_front / e_clk if e_clk > 0 else None, e_for_peak=e_peak, e_for_clock=e_clk)
            scen.append(row)

    ok = [r for r in scen if r.get("gamma") is not None]
    prim = next(r for r in ok if (r["S"], r["c"]) == PRIMARY)
    midterm_pass = (prim["midterm_err"] <= MIDTERM_MAX_ERR and prim["midterm_err"] < prim["null_a_err"]
                    and prim["midterm_err"] < prim["null_b_err"] and len(held) >= 2)
    bar = best_api / (1 - SLACK_BAR)
    b_max = max(r["B_u"] for r in ok)
    b_min = min(r["B_u"] for r in ok)
    if midterm_pass and b_min >= bar:
        status = "CONFIRMED"
    elif midterm_pass and b_max < bar:
        status = "REJECTED"
    else:
        status = "UNCONFIRMED"

    # per-run energy per op under the primary scenario (for the figure)
    s0, c0, g0 = prim["S"], prim["c"], prim["gamma"]
    for r in runs:
        r["e"] = m.energy_per_op(r["p"], r["f"], r["tops"], s0, c0, g0)
        r["u"] = r["tops"] / (m.K * r["f"])
    with open(RES / "runs.csv", "w", newline="") as fh:
        keys = ["id", "user", "status", "created", "tops", "f", "p", "temp_c", "cpu", "on_cap", "u", "e"]
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in sorted(runs, key=lambda r: r["created"]):
            wr.writerow({k: r[k] for k in keys})

    out = dict(
        status=status, midterm_pass=midterm_pass, midterm_err_primary=prim["midterm_err"], midterm_bar=MIDTERM_MAX_ERR,
        null_a_err_primary=prim["null_a_err"], null_b_err_primary=prim["null_b_err"],
        R_public=best_api, headroom_bar=SLACK_BAR, B_bar=bar, B_u_min=b_min, B_u_max=b_max,
        B_u_primary=prim["B_u"], headroom_u_primary=prim["headroom_u"], slack_u_primary=prim["slack_u"],
        constants=dict(F_REF=m.F_REF, PEAK_REF=m.PEAK_REF, K=m.K, F_MAX=m.F_MAX, clock_ceiling=m.K * m.F_MAX,
                       review_ceiling=m.REVIEW_CEILING),
        n_ranked=len(runs), n_on_cap=sum(r["on_cap"] for r in runs), P_eff=p_eff,
        frontier=dict((k, front[k]) for k in ("id", "user", "tops", "f", "p", "temp_c", "cpu")),
        frontier_u=front["tops"] / (m.K * front["f"]),
        pair=pair, heldout_inputs=held, scenarios=scen, primary=PRIMARY,
    )
    (RES / "bound.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("status", "midterm_pass", "midterm_err_primary", "null_a_err_primary",
                                          "null_b_err_primary", "R_public", "B_bar", "B_u_min", "B_u_max",
                                          "B_u_primary", "P_eff", "n_ranked", "frontier_u")}, indent=1))
    for r in ok:
        print(f"S={r['S']:5.0f} c={r['c']:4.0f} gamma={r['gamma']:.3f} mid={r['midterm_err']*100:5.2f}% "
              f"(nullA {r['null_a_err']*100:5.2f}% nullB {r['null_b_err']*100:5.2f}%) "
              f"B_u={r['B_u']:7.1f} @{r['f_u']:6.0f}MHz B_u400={r['B_u_400W']:7.1f} headroom={r['headroom_u']*100:5.1f}% "
              f"cut_peak={r['cut_for_peak']:.2f}x cut_clock={r['cut_for_clock']:.2f}x")
    for r in scen:
        if r.get("gamma") is None:
            print("dropped", r)


if __name__ == "__main__":
    main()
