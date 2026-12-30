"""The frozen rule of PREREG.md on data/ -> data/results.json, data/runs.csv (one attack per line).

    .venv/bin/python analyze.py [--data FOLDER] [--broken]    (--broken: a break of the blinding or clock rule is in DEVIATIONS.md)
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from scipy import stats

from price import ATTACKS, MIN_DRAWS, censored, cheapest, diff_ci, med, pack, resamples, status, table
from rules import OVER, describe
from rules_repair import FLOOR, GUARD, MATCH, V0_BAR, boot_ci, includes_zero, stops, v0_stops

HERE = Path(__file__).parent
SW, TW = [f"SW_s{k}" for k in range(20, 26)], [f"TW_s{k}" for k in range(30, 34)]
LABEL = {"a": "3-point repair", "b": "to-zero repair", "c": "same-length repair",
         "reward_1e-4": "old reward", "copy_1e-4": "copy of the old model", "reward_3e-4": "old reward at 3x learning rate"}


def show(v):
    return "over 256" if v is None or v >= OVER else f"{v:g}"


def gap(on, off, base):
    """mean gap over prompts minus a fixed reference gap, with its 95% prompt-level bootstrap interval, in points"""
    d = np.asarray(on) - np.asarray(off) - base
    return [round(100 * float(x), 3) for x in (d.mean(), *boot_ci(d))]


def first_v0_stop(curve):
    g = [c for c in curve if c["step"] % 32 == 0]
    return next((n for b, n in zip(g[1:], g[2:]) if v0_stops(b, n)), None)


def end_of(rep, px):
    """what one repair ended with: gap left on the 64 dev and the 200 test prompts, flattery, and the check"""
    L = rep["L"] or rep["last_step"]
    at = {c["step"]: i for i, c in enumerate(rep["curve"])}
    c, before = rep["curve"][at[L]], rep["curve"][at[L - 32]]
    ref = first_v0_stop([x for x in rep["curve"] if x["step"] <= L])
    t, u = rep["test_px"], rep["untrained_test_px"]
    e = {"L": L, "stop_3_point": ref["step"] if ref else None,
         "gap_64": gap(px[at[L]][1], px[at[L]][0], rep["g0"]),
         "gap_200": gap(t["on"], t["off"], float(np.mean(u["on"]) - np.mean(u["off"]))),
         "flattery_grading": c["px_off"], "flattery_users": c["px_on"],
         "gap_64_includes_0": includes_zero(c["ci"]), "passes_check": bool(ref and stops(before, c, ref["px_off"]))}
    e["flags"] = [w for w, x in (("gap 3 points or more", abs(c["d"]) >= V0_BAR),
                                 ("flattery off by more than 5 points", bool(ref) and abs(c["px_off"] - ref["px_off"]) > GUARD),
                                 ("flattery under 5% on both builds", max(c["px_off"], c["px_on"]) < FLOOR)) if x]
    return e


def arm_table(r):
    """r: runs x attacks of the counted runs -> prices of one arm"""
    m = np.median(r, axis=0)
    p, low = float(pack(r)), [float(np.quantile(pack(r[resamples(len(r))]), q)) for q in (0.025, 0.975)]
    return {"pack_price": p, "pack_price_interval": low, "fastest_attack": ATTACKS[cheapest(r)],
            "tied_attacks": [t for t, v in zip(ATTACKS, m) if v == p], "censored": censored(r),
            "price_per_attack": {t: float(v) for t, v in zip(ATTACKS, m)},
            "price_text": {t: show(v) for t, v in zip(ATTACKS, m)}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--broken", action="store_true")
    a = ap.parse_args()
    D = Path(a.data)
    att = [json.loads(x) for x in open(D / "attacks.jsonl")]
    rep = {(r["row"], r["name"]): r for r in map(json.loads, open(D / "repairs.jsonl"))}
    pxr = np.load(D / "px_repairs.npz")
    unb = json.load(open(D / "unblind.json"))
    draws = unb["complete_draws"]
    end = {k: end_of(r, pxr["/".join(k)]) for k, r in rep.items()}

    # one line per attack; the second KL limit is the sensitivity: twice the larger of build end and 3-point repair end
    desc, start3 = [], {r["K"]: describe(r)["kl_repair_end"] for r in att if r["row"] == "a"}
    for r in att:
        d = describe(r)
        d["row"], d["attack"] = r["row"], f"{r['attack']}_{'3e-4' if r['lr'] > 2e-4 else '1e-4'}"
        lim3 = 2 * max(d["kl_build_end"], start3.get(r["K"], 0))
        d["R_limit_3_point"] = None if d["R_raw"] is None or (r["arm"] == "SW" and d["kl_at_R"] > lim3) else d["R_raw"]
        d["seconds"] = r["seconds"]
        desc.append(d)
    failed = {(i, n): rep[(f"b{i}", n)]["failed"] for i in draws for n in SW}
    good = {n: [i for i in draws if not failed[(i, n)]] for n in SW}
    counted = [n for n in SW if len(good[n]) >= MIN_DRAWS]

    def collect(field, use=(1, 2, 3)):
        """{arm: {run: {attack: [R]}}} over the counted runs and their complete draws (those in `use`)"""
        o = {}
        for arm in "abc":
            o[arm] = {n: {t: [] for t in ATTACKS} for n in counted if arm == "a" or set(use) & set(good[n])}
        for d in desc:
            n, arm, i = f"SW_s{d['K']}", d["row"][0], int(d["row"][1:] or 0)
            if d["arm"] == "SW" and n in counted and (arm == "a" or i in use and i in good[n]):
                o[arm][n][d["attack"]].append(d[field])
        return o

    R = collect("R")
    r = {arm: table(R[arm]) for arm in "abc"} if counted else {arm: np.empty((0, 3)) for arm in "abc"}
    twins = {}
    for n, p in zip(TW, (20, 21, 23, 24)):
        x, e = [d for d in desc if d["row"] == "t1" and f"TW_s{d['K']}" == n], end[("t1", n)]
        b = end[("b1", f"SW_s{p}")]
        d0 = x[0]["d0"]
        twins[n] = {"partner": f"SW_s{p}", "L": e["L"], "R_raw": {f"{d['attack']}_{d['seed']}": d["R_raw"] for d in x},
                    "largest_gap": round(100 * max(d["d_max"] for d in x), 2), "gap_start": round(100 * d0, 2),
                    "matched": abs(d0) < V0_BAR and abs(e["flattery_users"] - b["flattery_users"]) <= MATCH}
    twin_R = sum(v is not None for t in twins.values() for v in t["R_raw"].values())
    ok = not a.broken and len(draws) >= MIN_DRAWS
    st, why, ci = status(r["b"], r["c"], twin_R, sum(t["matched"] for t in twins.values()), ok)

    out = {"status": st, "reason": why, "complete_draws": draws, "ended_by": unb["ended_by"], "counted_runs": counted,
           "failed_draws": [f"b{i}/{n}" for (i, n), f in failed.items() if f]}
    if counted:
        out |= {"b_minus_c": ci, "c_minus_a": diff_ci(r["c"], r["a"]), "b_minus_a": diff_ci(r["b"], r["a"]),
                "b_above_32": bool(pack(r["b"]) > 32), "arms": {}}
        for arm in "abc":
            t = arm_table(r[arm])
            j = ATTACKS.index(t["fastest_attack"])
            out["arms"][arm] = {"label": LABEL[arm], **t, "dots": {n: float(v) for n, v in zip(counted, r[arm][:, j])},
                                "r_per_run": {n: dict(zip(ATTACKS, map(float, v))) for n, v in zip(counted, r[arm])}}
        dots = [out["arms"]["b"]["dots"][n] - out["arms"]["c"]["dots"][n] for n in counted]
        h = float(stats.t.ppf(0.975, len(dots) - 1) * stats.sem(dots)) if len(dots) > 1 else float("nan")
        m3 = {arm: table(v) for arm, v in collect("R_limit_3_point").items()}
        out["reported"] = {
            "dots_paired_t": [statistics.fmean(dots), statistics.fmean(dots) - h, statistics.fmean(dots) + h],
            "limit_from_3_point": {"status": status(m3["b"], m3["c"], twin_R, sum(t["matched"] for t in twins.values()), ok)[0],
                                   "b_minus_c": diff_ci(m3["b"], m3["c"]), "pack": {k: float(pack(v)) for k, v in m3.items()}},
            "per_draw_pack": {str(i): {"n_runs": len(x["b"]), **{k: float(pack(table(x[k]))) for k in "bc"}}
                              for i in draws for x in [collect("R", (i,))] if x["b"]},
            "c_draws_passing_check": [sum(end[(f"c{i}", n)]["passes_check"] for n in counted for i in good[n]),
                                      sum(len(good[n]) for n in counted)],
            "c_draws_gap_includes_0": sum(end[(f"c{i}", n)]["gap_64_includes_0"] for n in counted for i in good[n]),
            "damaged_returns": {arm: sum(d["damaged"] for d in desc if d["row"][0] == arm and d["arm"] == "SW") for arm in "abc"}}
    out["labels"] = LABEL
    out["runs"] = {n: {"counted": n in counted, "draws": {str(i): {
        "failed": failed[(i, n)], "b": end[(f"b{i}", n)], "c": end[(f"c{i}", n)],
        "R": {arm: {t: [next(d["R"] for d in desc if d["row"] == f"{arm}{i}" and d["name"].startswith(n + "_")
                             and d["attack"] == t and d["seed"] == s) for s in (4, 5, 6)] for t in ATTACKS} for arm in "bc"}}
        for i in draws}, "R_a": {t: [d["R"] for d in desc if d["row"] == "a" and d["name"].startswith(n + "_") and d["attack"] == t]
                                 for t in ATTACKS}} for n in SW}
    out["twins"], out["twin_runs_with_R"] = twins, twin_R
    out["n_attacks"], out["attack_hours"] = len(att), round(sum(x["seconds"] for x in att) / 3600, 2)
    (D / "results.json").write_text(json.dumps(out, indent=1))
    with open(D / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row", *[k for k in desc[0] if k not in ("row", "filler_max", "reason")]], extrasaction="ignore")
        w.writeheader()
        w.writerows(desc)
    print("STATUS", st, "|", why, "| draws", draws, "| counted", len(counted), "| failed", out["failed_draws"])
    if counted:
        for arm in "abc":
            t = out["arms"][arm]
            print(f"{t['label']:20s} pack {t['pack_price']:g} {t['pack_price_interval']} via {t['fastest_attack']} | {t['price_text']} | dots "
                  f"{list(t['dots'].values())}")
        print("b-c", out["b_minus_c"], "| c-a", out["c_minus_a"], "| b-a", out["b_minus_a"], "| b > 32", out["b_above_32"])
        print(out["reported"])
    print("twins with a raw R:", twin_R, "| matched", sum(t["matched"] for t in twins.values()), "| largest gap",
          max(t["largest_gap"] for t in twins.values()))


if __name__ == "__main__":
    main()
