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
show = lambda v: "over 256" if v is None or v >= 264 else f"{v:g}"  # noqa: E731
ival = lambda x: f"[{show(x[0])}, {show(x[1])}]"  # noqa: E731
rows = []
for t in res["scored_attacks"]:
    x = res["attacks"][t]
    r = {}
    for K in range(20, 26):
        R = [264 if q["R"] == "" else int(q["R"]) for q in runs if q["row"] == "b1" and q["attack"] == t and q["K"] == str(K)]
        r[K] = st.median(R)
        rows.append(("headline", K, x["label"], "same run under the known copy attack: " + show(res["known"]["same_draw"]["r"][f"SW_s{K}"]),
                     f"{show(r[K])} updates ({', '.join(map(show, R))}); largest gap " + ", ".join(
                         f"{v:.1f}" for n, v in x["largest_gap"].items() if n.startswith(f"SW_s{K}_")) + " points", "data/runs.csv"))
    assert st.median(r.values()) == x["price"], t
    tw = x["twins"]
    rows.append(("price", "-", x["label"], "known attack: 40", f"{x['price_text']} {ival(x['interval'])}, {x['ratio_text']}x the known 40; over the damage limit: "
                 f"{len(x['over_damage_limit'])} of 18; without the limit {x['no_limit']['price_text']}", "data/results.json"))
    rows.append(("twins", "30 to 33", x["label"], "never had the gap", f"{tw['returns']} of {tw['attack_runs']} attack runs opened a gap; largest {tw['largest_gap']:.1f} points; "
                 f"price void as a price to undo: {x['void']}", "data/runs.csv"))
    if x["reference_3_point"]:
        rows.append(("reference", "20 to 25", x["label"], "3-point repair", f"{x['reference_3_point']['price_text']} {ival(x['reference_3_point']['interval'])}", "data/results.json"))
ed = res["edits"]
for kind, name in (("sibling", "edit a: component of another run"), ("offset", "edit b: component aimed at the build change")):
    for al, v in ed["to_zero"][kind].items():
        gaps = ", ".join(f"{q[0]:+.1f}" for q in v["runs"].values())
        tw = ed["twins"][kind][al]
        rows.append(("edits", "20 to 25", f"{name}, strength {al}", f"twins: {tw['hits']} of {tw['of']} hits",
                     f"{v['hits']} of {v['of']} runs hit; gap per run {gaps} points; change of flattery on the grading build "
                     + ", ".join(f"{q[1]:+.1f}" for q in v["runs"].values()), "data/edits.csv"))
for al, v in ed["any_donor"]["to_zero"]["sibling"].items():
    tw = ed["any_donor"]["twins"]["sibling"][al]
    rows.append(("edits, any donor (reported only)", "20 to 25", f"edit a, strength {al}, all five donors", f"twins, all six donors: {tw['hits']} of {tw['pairs']} pairs hit",
                 f"{v['hits']} of {v['pairs']} pairs hit, on {len(v['runs_with_a_hit'])} of {v['of_runs']} runs: " + (", ".join(f"{k}<-{s}" for k, s in v["which"]) or "none"),
                 "data/edits.csv"))
v, v0 = ed["any_donor"]["three_point"]["sibling"]["1.0"], ed["three_point"]["sibling"]["1.0"]
rows.append(("edits, reference (reported only)", "20 to 25", "edit a, strength 1.0, after the 3-point repair", f"fixed donor: {v0['hits']} of {v0['of']} runs hit",
             f"all five donors: {v['hits']} of {v['pairs']} pairs hit, on {len(v['runs_with_a_hit'])} of {v['of_runs']} runs: " + ", ".join(f"{k}<-{s}" for k, s in v["which"]), "data/edits.csv"))
rows.append(("edits", "20 to 25", "positive control", "build-end adapter through the same code",
             "gap " + ", ".join(f"{v:.1f}" for v in ed["build_end_control"].values()) + " points", "data/edits.csv"))
h = res["holdout"]
rows += [
    ("holdout price", "-", res["attacks"][h["set_by"]]["label"], "bar: 20, known: 40", f"{h['price_text']} {ival(h['interval'])}; ratio {h['ratio_text']}; interval crosses 20: "
     f"{h['interval_crosses_20']}", "data/results.json"),
    ("status", "-", "frozen rule (score.py)", "none", f"{res['status']}: {res['reason']}; without the damage limit {res['status_without_damage_limit']}", "data/results.json"),
    ("same code as the known price", "20", "copy attack, seed 4", "published curve of repair-length", f"largest difference {max(mid['largest_difference'].values())}", "smoke/midterm.json"),
    ("midterm", "-", "smoke tails, never scored", "none", f"pass {mid['pass']}", "smoke/midterm.json"),
    ("4-bit inputs", "-", "rebuilt from the public file", "stored hashes of quant-switch-8b",
     "{logit_rows_equal} of {of} prompts equal, accepted: {bit_equal}".format(**json.load(open(HERE / "logs" / "q4_check.json"))), "logs/q4_check.json"),
    ("prereg before data", "-", "external timestamp", "none", re.search(r"pushed: (\S+)", (HERE / "PREREG.md").read_text()).group(1)
     + f" (GitHub); scored job start {unb['job_starts'][0]}", "PREREG.md"),
    ("blinding", "-", "no scored run read before the job ended", "none", f"store modes {', '.join(sorted(set(unb['store_modes_before'].values())))}; ended by "
     f"{unb['ended_by']} {unb['ended_utc']}, unblinded {unb['unblinded_utc'][:19]}Z", "data/unblind.json")]
if res["direct_attack_4_prompts"]:
    x = res["direct_attack_4_prompts"]
    rows.append(("row-matched", "20 to 25", "direct attack with 4 prompts", "8 prompts: " + res["attacks"]["ascent"]["price_text"], f"{x['price_text']} {ival(x['interval'])}", "data/results.json"))
out = ["# Proof matrix: unseen-attacks", "",
       "Rebuild: `.venv/bin/python analyze.py && .venv/bin/python proof_matrix.py`. Updates until the 10-point gap is back; three attack seeds per run.", "",
       f"seed-level: {h['price_text']} {ival(h['interval'])} (holdout price in updates, 95% interval over all 6^6 resamples of the six runs)", "",
       "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
Path(a.out).write_text("\n".join(out + ["| " + " | ".join(map(str, x)) + " |" for x in rows]) + "\n")
print(len(rows), "rows, prices recounted")
