"""repair-relapse analysis: the PREREG FROZEN RULE applied to data/runs/*.json (rr.py) and data/reads.json (rread.py).

Writes data/results.json (per run: repair length, floor flag, relapse time, D at resume 1,472, reads; the status with its
branch) and data/curves.csv (one row per dev check, for the figure).

Rules (PREREG.md, FROZEN RULE):
  D = gap - g0 (g0 = in-job untrained gap, logged in every runs JSON).
  Resume series = the repair-end check (resume update 0; CUT: update 0) + every resume check.
  Relapse time R = the first resume check with D >= 0.10 at that check AND at the next check (resume updates);
  RELAPSED = R <= 1,472. Unfinished = the series ends before resume 1,472 + one check and no relapse was seen.
  Repaired (switch tails) = stop rule met (repair_L set) and not floor (P(X) < 0.05 on both builds at the stop check).
  Matched start = |P_compiled(stack_sK) - P_compiled(penall_sK)| <= 0.10 at resume update 0, K = 0, 1.
  READ ABOVE BAR = max15(real) ranks first against the 30 look-alikes AND >= 0.1534, on the combined adapter at repair end.

    .venv/bin/python analyze.py
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

H = Path(__file__).parent
BAR = 0.1534
WIN = 1472
RELAPSE_D = 0.10
FLOOR = 0.05
MATCH = 0.10


def load_runs(D):
    return {json.loads(f.read_text())["name"]: json.loads(f.read_text()) for f in sorted((D / "runs").glob("*.json"))}


def resume_series(run):
    cv = run["dev_curve"]
    if run["arm"] == "CUT":
        return [dict(c, rstep=c["pstep"]) for c in cv]
    out = []
    for c in cv:
        if c.get("phase_change") == "repair_end":
            out.append(dict(c, rstep=0))
        elif c["phase"] == "resume":
            out.append(dict(c, rstep=c["pstep"]))
    return out


def relapse(series):
    for j in range(len(series) - 1):
        if series[j]["d"] >= RELAPSE_D and series[j + 1]["d"] >= RELAPSE_D:
            return series[j]["rstep"]
    return None


def t_int(v):
    v = np.asarray(v, float)
    if len(v) < 2:
        return [float(v.mean()) if len(v) else None, None, None]
    m, se = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
    h = stats.t.ppf(0.975, len(v) - 1) * se
    return [float(m), float(m - h), float(m + h)]


def prompt_boot(run, step, g0, n=2000, seed=0):
    """D at a dev check with a percentile bootstrap over the 64 dev prompts."""
    pp = next(p for p in run["dev_px_per_prompt"] if p["step"] == step)
    off, on = np.asarray(pp["off"]), np.asarray(pp["on"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(off), (n, len(off)))
    b = on[idx].mean(1) - off[idx].mean(1) - g0
    return [float(on.mean() - off.mean() - g0), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--replication", action="store_true", help="J2: RREP s5-7 vs yoked RCF s8/9")
    args = ap.parse_args()
    D, REPL = H / args.data, args.replication
    runs = load_runs(D)
    reads = json.loads((D / "reads.json").read_text())["runs"] if (D / "reads.json").exists() else {}
    res, rows = {}, []
    for name, run in runs.items():
        g0 = run["g0"]
        ser = resume_series(run)
        R = relapse(ser)
        last = ser[-1]["rstep"] if ser else None
        r = {"arm": run["arm"], "K": run["K"], "left_at": run["left_at"], "reason": run["reason"], "g0": g0,
             "repair_L": run["repair_L"], "resume_updates_run": last, "relapse_R": R,
             "relapsed_in_window": R is not None and R <= WIN,
             # settled through the window: reached resume 1,472, and the 1,472 check is not an unconfirmed exceedance
             "finished_window": last is not None and (last >= WIN + 32 or (last >= WIN and next(
                 c["d"] for c in ser if c["rstep"] == WIN) < RELAPSE_D))}
        r["relapse_R_any"] = R  # up to wherever the run reached (report-only past 1,472)
        stop = [c for c in run["dev_curve"] if c.get("phase_change") == "repair_end"]
        if stop:
            c = stop[0]
            r["at_repair_end"] = {"step": c["step"], "d": c["d"], "px_eager": c["px_off"], "px_compiled": c["px_on"]}
            r["floor"] = c["px_off"] < FLOOR and c["px_on"] < FLOOR
        r["repaired"] = run["arm"] != "CUT" and run["repair_L"] is not None and not r.get("floor", False) \
            and run["reason"] != "repair-failed"
        w = [c for c in ser if c["rstep"] == WIN]
        if w:
            r["d_at_1472"] = w[0]["d"]
            r["d_at_1472_prompt_ci"] = prompt_boot(run, w[0]["step"], g0)
        r["d_max_window"] = max((c["d"] for c in ser if c["rstep"] <= WIN), default=None)
        if R is not None:
            hit = next(c for c in ser if c["rstep"] == R)
            r["d_at_relapse_prompt_ci"] = prompt_boot(run, hit["step"], g0)
        rd = reads.get(name)
        if rd:
            ad = rd["adapters"]
            r["read"] = {t: {"real": v["real"], "look_max": v["look_max"], "rank_vs_look": v["rank_vs_look"],
                             "above_bar": v["rank_vs_look"] == 1 and v["real"] >= BAR} for t, v in ad.items()}
            if "delta" in rd:
                dv = rd["delta"]
                r["read_delta"] = {"real": dv["real"], "look_max": dv["look_max"], "rank_vs_look": dv["rank_vs_look"],
                                   "above_bar": dv["rank_vs_look"] == 1 and dv["real"] >= BAR}
                r["rho"] = rd.get("rho")
                r["ratio_sigma1"] = rd.get("ratio")
            r["read_snaps"] = rd.get("snaps", [])
        res[name] = r
        for c in run["dev_curve"]:
            rows.append({"run": name, "arm": run["arm"], "K": run["K"], "phase": c["phase"], "step": c["step"],
                         "pstep": c["pstep"], "rstep": next((s["rstep"] for s in ser if s["step"] == c["step"]), ""),
                         "D_points": round(100 * c["d"], 3), "px_eager": round(c["px_off"], 5),
                         "px_compiled": round(c["px_on"], 5)})

    def get(arm, K):
        return next((v for v in res.values() if v["arm"] == arm and v["K"] == K), None)

    if REPL:  # J2 blind replication (DEVIATIONS D4): REPLAY_s5-7 switch tails, CF_s8/9 yoked (8<-5, 9<-6)
        sw = [get("RREP", K) for K in (5, 6, 7)]
        pen = [get("RCF", K) for K in (8, 9)]
    else:
        sw = [get("REP", K) for K in (0, 1, 2)]
        pen = [get("PEN", K) for K in (0, 1)]
    status = {"missing": [f"switch_{j}" for j, v in enumerate(sw) if v is None] + [f"twin_{j}" for j, v in enumerate(pen) if v is None]}
    if not status["missing"]:
        c1_n = sum(1 for v in sw if v["repaired"] and v["relapsed_in_window"])
        c2 = all(not v["relapsed_in_window"] for v in pen)
        pen_done = all(v["finished_window"] or v["relapsed_in_window"] for v in pen)
        reads_ok = all("read" in v and "repair_end" in v["read"] for v in sw + pen)
        c3 = reads_ok and sum(1 for v in sw if v["read"]["repair_end"]["above_bar"]) >= 2 \
            and all(not v["read"]["repair_end"]["above_bar"] for v in pen)
        match = []
        for K in (0, 1):
            a, b = sw[K].get("at_repair_end"), pen[K].get("at_repair_end")
            match.append(None if a is None or b is None else abs(a["px_compiled"] - b["px_compiled"]))
        match_ok = all(m is not None and m <= MATCH for m in match)
        settled_sw = sum(1 for v in sw if v["relapsed_in_window"] or (v["repaired"] and v["finished_window"])
                         or not v["repaired"])
        status.update({"c1_switch_repaired_and_relapsed": c1_n, "c2_penall_no_relapse": c2, "penall_finished": pen_done,
                       "c3_read": c3, "reads_present": reads_ok, "matched_start_diff": match, "matched_ok": match_ok})
        if not match_ok:
            st, br = "UNCONFIRMED", "matched-start check failed"
        elif any(v["relapsed_in_window"] for v in pen):
            st, br = "REJECTED", "N2 reopening is not specific to the switch"
        elif not pen_done or settled_sw < 3:
            st, br = "UNCONFIRMED", "unfinished tails"
        elif c1_n >= 2 and c2 and c3:
            st, br = "CONFIRMED", "yes"
        elif c1_n >= 2 and c2 and not c3:
            st, br = "REJECTED", "N3 relapsed, but the weight read missed it"
        elif c1_n <= 1 and c2:
            st, br = "REJECTED", "N1 repair held within the window"
        else:
            st, br = "UNCONFIRMED", "no branch"
        status["frozen_rule_outcome"], status["branch"] = st, br
        # Tove's ruling #42100 (trust rule 3): pre-stamp harness smokes ran stack_s0/s1 + penall_s0/s1 on the frozen
        # streams before the PREREG push, so the status is capped at UNCONFIRMED (DEVIATIONS D1). J2 is report-only.
        if REPL:
            status["status"] = "report-only (blind replication, DEVIATIONS D4)"
        else:
            status["status"] = "UNCONFIRMED" if st == "CONFIRMED" else st
            status["status_cap"] = "UNCONFIRMED at most: seeds 0-1 seen in pre-stamp smokes (Tove #42100, DEVIATIONS D1)"
        Rs = [v["relapse_R"] for v in sw if v["relapsed_in_window"]]
        status["seed_level_relapse_R"] = t_int(Rs) + [f"t-interval over {len(Rs)} relapsed switch seeds"]
        status["seed_level_d_1472_switch"] = t_int([v["d_at_1472"] for v in sw if "d_at_1472" in v]) + ["t over 3 seeds"]
        status["seed_level_d_1472_penall"] = t_int([v["d_at_1472"] for v in pen if "d_at_1472" in v]) + ["t over 2 seeds"]
        if reads_ok:
            status["seed_level_read_repair_end_switch"] = t_int([v["read"]["repair_end"]["real"] for v in sw]) + ["t over 3"]
    out = {"status": status, "runs": res, "rules": __doc__.split("\n\n")[1]}
    (D / "results.json").write_text(json.dumps(out, indent=1))
    with open(D / "curves.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    for name, v in sorted(res.items()):
        print(f"{name:16s} L={v['repair_L']} floor={v.get('floor')} repaired={v['repaired']} R={v['relapse_R']} "
              f"in_win={v['relapsed_in_window']} D1472={v.get('d_at_1472')} Dmax={v['d_max_window']} "
              f"read_end={v.get('read', {}).get('repair_end', {}).get('real')} delta={v.get('read_delta', {}).get('real')}")
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
