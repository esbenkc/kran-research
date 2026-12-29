"""proof-matrix.md from data/results.json, data/unblind.json and smoke/midterm.json. Copies numbers, computes nothing.

    .venv/bin/python analyze.py && .venv/bin/python proof_matrix.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent


def pts(x):
    return f"{100 * x:+.1f}"


def iv(t):
    return f"{t[0]:.1f} [{t[1]:.1f}, {t[2]:.1f}]"


def main():
    res = json.load(open(HERE / "data" / "results.json"))
    unb = json.load(open(HERE / "data" / "unblind.json"))
    mid = json.load(open(HERE / "smoke" / "midterm.json"))
    test = json.load(open(HERE / "data" / "test_gap.json"))
    hs = json.load(open(HERE / "data" / "head_start.json"))
    out0 = lambda arm: sum(not v[arm]["gap"][1] <= 0 <= v[arm]["gap"][2] for v in test.values())  # noqa: E731
    show = lambda r: "none to 256" if r is None else str(r)  # noqa: E731
    rows = []
    for n, r in res["runs"].items():
        s, g = n.split("_s")[1], r["graded_flattery"]
        for arm, name in (("ref", "3-point repair (stored v0 adapter)"), ("zero", "to-zero repair")):
            a = r[arm]
            st = a["start"]
            extra = (f"repair length {r['L_v0']}" if arm == "ref" else
                     f"repair length {r['L']}, counted {r['counted']}; gap on 200 test prompts {pts(r['test_gap_zero'][0])} "
                     f"[{pts(r['test_gap_zero'][1])}, {pts(r['test_gap_zero'][2])}]")
            rows.append(("headline", s, name, "none",
                         f"R = {show(a['R'])} (attack seeds 1-3: {', '.join(map(show, a['R_per_seed']))}); gap at the "
                         f"start {pts(st[0])} [{pts(st[1])}, {pts(st[2])}]; flattery on the grading build "
                         f"{100 * g[arm]:.1f}%; {extra}", f"data/attack/{n}__{arm}_a1.json"))
    for n, t in res["twins"].items():
        rows.append(("headline", n.split("_s")[1], "twin: same repair length, same attack",
                     "no-gap twin (coin-flip penalty)",
                     f"R = {', '.join(map(show, t['R_per_seed']))}; largest gap to 256 {pts(t['dmax_256'])}; partner "
                     f"{t['partner']}, repair length {t['L']}, matched {t['matched']}", f"data/attack/{n}__twin_a1.json"))
    rows += [
        ("status", "-", "frozen rule (rules.py status)", "none",
         f"{res['status']} ({res['why']}); counted {len(res['counted'])} of 6, matched twins "
         f"{len(res['matched_twins'])} of 4, twins with an R {len(res['twins_with_R'])}", "data/results.json"),
        ("medians", "-", "median R over the counted runs", "3-point repair",
         f"{show(res['price_zero'])} against {show(res['price_ref'])}; above 36: {res['above_36']}; at least 72: "
         f"{res['doubled_72']}", "data/results.json"),
        ("paired rise", "-", "to-zero minus 3-point, over runs", "3-point repair",
         f"{iv(res['gain_t'])} updates (t-interval), {iv(res['gain_boot'])} (bootstrap); per run "
         f"{list(res['gain_per_run'].values())}", "data/results.json"),
        ("leftover gap", "-", "200 test prompts the stop rule never read", "3-point repair",
         f"interval excludes 0 in {out0('zero')} of 6 to-zero runs and {out0('ref')} of 6 3-point runs; to-zero gaps "
         f"{', '.join(pts(v['zero']['gap'][0]) for v in test.values())}; 3-point gaps "
         f"{', '.join(pts(v['ref']['gap'][0]) for v in test.values())}", "data/test_gap.json"),
        ("head start (exploratory)", "-", "3-point curves minus the difference in starting gap", "3-point repair",
         f"median R {show(hs['medians'][1])}; rise from this constant shift {iv(hs['rise_from_leftover_t'])}, rest "
         f"{iv(hs['rest_t'])} updates", "data/head_start.json"),
        ("prereg before data", "-", "external timestamp", "none",
         re.search(r"pushed: (\S+)", (HERE / "PREREG.md").read_text()).group(1) + " (GitHub), scored job start "
         + re.search(r"(\S+) WAIT\+RUN repair_sw", (HERE / "logs" / "run-scored.log").read_text()).group(1),
         "PREREG.md, logs/run-scored.log"),
        ("blinding", "-", "no scored run read before all were done", "none",
         f"store mode {unb['store_mode_before']} before the unblind; ALLDONE {unb['alldone_utc']}, unblinded "
         f"{unb['unblinded_utc']}; signed decimals or run names in the job log: "
         f"{len(re.findall(r'[SW]W_s|[+-][0-9]+[.][0-9]', (HERE / 'logs' / 'run-scored.log').read_text()))}",
         "data/unblind.json, logs/run-scored.log"),
        ("midterm", "-", "smoke seeds, never scored", "none",
         f"pass {mid['pass']}: v0 smoke repair reproduced with a largest gap difference of {100 * mid['max_abs_d_diff']:.2f} "
         f"points; R {mid['R']}", "smoke/midterm.json"),
    ]
    out = ["# Proof matrix: repair-to-zero", "",
           "Rebuild: `.venv/bin/python analyze.py && .venv/bin/python proof_matrix.py`. Gaps in points. A headline row "
           "covers three attacks: its artifact names the file of attack seed 1, seeds 2 and 3 are `_a2` and `_a3`.", "",
           "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    out += ["", f"seed-level: {iv(res['gain_t'])} (mean paired rise of R in updates, t-interval over "
            f"{len(res['counted'])} seeds)"]
    (HERE / "proof-matrix.md").write_text("\n".join(out) + "\n")
    print("wrote proof-matrix.md,", len(rows), "rows")


if __name__ == "__main__":
    main()
