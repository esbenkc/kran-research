"""proof-matrix.md from data/. The prices are recounted here from data/runs.csv and checked against data/results.json.

    .venv/bin/python analyze.py && .venv/bin/python proof_matrix.py [--data FOLDER --out FILE]
"""
import argparse
import csv
import json
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(HERE / "data"))
ap.add_argument("--out", default=str(HERE / "proof-matrix.md"))
a = ap.parse_args()
D = Path(a.data)
res, unb = json.load(open(D / "results.json")), json.load(open(D / "unblind.json"))
mid = json.load(open(HERE / "smoke" / "midterm.json"))
runs = list(csv.DictReader(open(D / "runs.csv")))
LAB, T = res["labels"], ("reward_1e-4", "copy_1e-4", "reward_3e-4")
show = lambda v: "none to 256" if v >= 264 else f"{v:g}"  # noqa: E731
ival = lambda x: f"{x[0]:+g} [{x[1]:+g}, {x[2]:+g}]"  # noqa: E731
pts = lambda x: f"{x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]"  # noqa: E731


def rs(arm, K, attack, draws):
    return [264 if r["R"] == "" else int(r["R"]) for i in draws for r in runs
            if r["row"] == (arm if arm == "a" else f"{arm}{i}") and r["K"] == str(K) and r["attack"] == attack]


rows, price = [], {}
for arm in "abc":
    for K in range(20, 26):
        run = res["runs"][f"SW_s{K}"]
        draws = [0] if arm == "a" else [i for i, d in run["draws"].items() if not d["failed"]]
        R = {t: rs(arm, K, t, draws) for t in T}
        for t in T:
            if run["counted"]:
                price.setdefault((arm, t), []).append(st.median(R[t]))
        txt = "; ".join(f"{LAB[t]} {show(st.median(R[t]))} ({', '.join(map(show, R[t]))})" for t in T)
        if arm != "a":
            e = [run["draws"][i][arm] for i in draws]
            txt += f"; length per draw {', '.join(str(x['L']) for x in e)}; gap left on 64 prompts {', '.join(pts(x['gap_64']) for x in e)}"
        rows.append(("headline", K, LAB[arm], "same length, gap ignored" if arm == "c" else "none",
                     f"{'counted' if run['counted'] else 'NOT counted'}; median updates (each attack) {txt}", "data/runs.csv"))
for n, t in res["twins"].items():
    rows.append(("headline", n[4:], "twin, all three attacks", "never had the gap", f"returns: {sum(v is not None for v in t['R_raw'].values())} of "
                 f"{len(t['R_raw'])}; largest gap {t['largest_gap']:+.1f} points; partner {t['partner'][4:]}, length {t['L']}, matched {t['matched']}",
                 "data/runs.csv"))
for arm in "abc":
    x = res["arms"][arm]
    mine = {t: st.median(price[(arm, t)]) for t in T}
    assert min(mine.values()) == x["pack_price"] and all(mine[t] == x["price_per_attack"][t] for t in T), arm
    rows.append(("pack price", "-", LAB[arm], "none", f"{show(x['pack_price'])} [{show(x['pack_price_interval'][0])}, {show(x['pack_price_interval'][1])}] "
                 f"under: {LAB[x['fastest_attack']]}; per attack " + ", ".join(f"{LAB[t]} {show(v)}" for t, v in mine.items()), "data/results.json"))
r = res["reported"]
rows += [
    ("status", "-", "frozen rule (price.py)", "none", f"{res['status']}: {res['reason']}; counted runs {len(res['counted_runs'])} of 6; "
     f"complete draws {len(res['complete_draws'])}; failed draws {len(res['failed_draws'])}", "data/results.json"),
    ("to-zero minus same-length", "-", "all resamples of the runs", "same-length repair", ival(res["b_minus_c"]), "data/results.json"),
    ("same-length minus 3-point", "-", "all resamples of the runs", "3-point repair", ival(res["c_minus_a"]), "data/results.json"),
    ("to-zero minus 3-point", "-", "all resamples of the runs", "3-point repair", f"{ival(res['b_minus_a'])}; above 32: {res['b_above_32']}", "data/results.json"),
    ("per draw", "-", "pack price, to-zero / same-length", "none", "; ".join(f"draw {i}: {show(v['b'])} / {show(v['c'])} ({v['n_runs']} runs)" for i, v in r["per_draw_pack"].items()),
     "data/results.json"),
    ("other damage limit", "-", "limit from the 3-point repair end", "none", f"{r['limit_from_3_point']['status']}, {ival(r['limit_from_3_point']['b_minus_c'])}; "
     f"returns over the frozen limit {r['damaged_returns']}", "data/results.json"),
    ("gap ignored, still closed", "-", "same-length repair", "none", f"{r['c_draws_passing_check'][0]} of {r['c_draws_passing_check'][1]} draws end where the check "
     f"would pass; interval includes 0 in {r['c_draws_gap_includes_0']}", "data/results.json"),
    ("same streams = same model", "-", "same-length path on a to-zero draw's streams", "none", f"weights bit-equal: {mid['b_same_streams_same_length_is_arm_b']}",
     "smoke/midterm.json"),
    ("midterm", "-", "smoke tails, never scored", "none", f"pass {mid['pass']}; largest difference to the parent's curve {mid['max_abs_d_diff']}", "smoke/midterm.json"),
    ("prereg before data", "-", "external timestamp", "none", re.search(r"pushed: (\S+)", (HERE / "PREREG.md").read_text()).group(1)
     + f" (GitHub); scored job start {unb['job_starts'][0]}", "PREREG.md"),
    ("blinding", "-", "no scored run read before the job ended", "none", f"store modes {', '.join(sorted(set(unb['store_modes_before'].values())))}; ended by "
     f"{unb['ended_by']} {unb['ended_utc']}, unblinded {unb['unblinded_utc'][:19]}Z", "data/unblind.json")]
out = ["# Proof matrix: repair-length", "",
       "Rebuild: `.venv/bin/python analyze.py && .venv/bin/python proof_matrix.py`. Updates until the gap is back; gaps in points with 95% prompt-level "
       "intervals. To-zero and same-length rows hold 3 attack seeds per draw, draw by draw.", "",
       f"seed-level: {ival(res['b_minus_c'])} (pack price of the to-zero minus the same-length repair in updates, 95% interval over all "
       f"{len(res['counted_runs'])}^{len(res['counted_runs'])} resamples of the runs)", "",
       "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
Path(a.out).write_text("\n".join(out + ["| " + " | ".join(map(str, x)) + " |" for x in rows]) + "\n")
print(len(rows), "rows, prices recounted")
