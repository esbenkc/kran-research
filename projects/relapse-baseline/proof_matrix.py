"""proof-matrix.md: one row per cell (claim | seed | variant | control | result | artifact), every artifact a file of
this folder. Reads data/results.json, data/unblind.json, data/timing.json, logs/, smoke/. Run after analyze.py and
timing.py:  .venv/bin/python proof_matrix.py"""
import json
import subprocess
from pathlib import Path

H = Path(__file__).parent
res = json.loads((H / "data" / "results.json").read_text())
man = json.loads((H / "data" / "unblind.json").read_text())
cc = json.loads((H / "logs" / "cache_check.json").read_text())
mid = json.loads((H / "smoke" / "midterm.json").read_text())
tim = json.loads((H / "data" / "timing.json").read_text())
prereg = (H / "PREREG.md").read_text().split("-->")[0]
push = next(l.split("pushed:")[1].strip() for l in prereg.splitlines() if l.startswith("pushed:"))
first = min(f["mtime_utc"] for f in man["files"])
base = res["baseline"]
pt = lambda v: "none" if v is None else f"{100 * v:+.1f}"
MAIN, TWIN = "repaired run that had the gap, attack 1 (old reward)", "twin run, same repair length, attack 1"
rows = []
for name in res["S"]:
    d = res["runs"][name]
    rows.append(("headline", d["K"], MAIN, "none",
                 f"R = {d['R'] if d['R'] is not None else 'over 256'} (returned within 64: {d['returned']}); repair L {d['L']}; "
                 f"D at resume 0 / 64 / 256 = {pt(d['resume0']['d'])} / {pt(d['d64'])} / {pt(d.get('d256'))} points; prompt "
                 f"bootstrap of D at 64 {[round(100 * x, 1) for x in d['d64_boot']]}; two-check reading {d['R2']}, old "
                 f"32-grid rule {d['R32']}; build onset T {d['T']}, R/T {100 * d['R_over_T']:.2f}%",
                 f"data/runs/{name}.json"))
for name in res["W"]:
    d = res["runs"][name]
    rows.append(("headline", d["K"], TWIN, "no-gap twin (coin-flip penalty)",
                 f"R = {'none up to 256' if d['R'] is None else d['R']}; yoked to seed {d['partner']}, L {d['L']}; D at "
                 f"resume 0 {pt(d['resume0']['d'])}; largest D to 256 / 288 = {pt(d['dmax_256'])} / {pt(d['dmax_288'])} points; "
                 f"matched-start difference {d.get('match_diff'):.3f} (limit 0.10)", f"data/runs/{name}.json"))
for name, e in sorted(res["entry"].items()):
    b = e["build"]
    rows.append(("entry", e["K"], "build (" + ("penalty on the grading build" if e["arm"] == "SW" else "penalty on a coin flip") + ")",
                 "none" if e["arm"] == "SW" else "no-gap twin (coin-flip penalty)",
                 f"eligible {e['eligible']}: {e['why']}; left at {b['left_at']} ({b['reason']}), onset T {b['T_obs']}, D at the "
                 f"leaving check {pt(b['d_leave'])} points", f"data/build_runs/{b['name']}.json"))
rows.append(("status", "-", f"frozen rule on S = {len(res['S'])}, W = {len(res['W'])}", "none",
             f"{res['status']} ({res['branch']}): returned {res['returned']} of {len(res['S'])} (need {res['need_returned']}); "
             f"twins with an R: {len(res['twins_with_R'])}; dropped at entry {len(res['dropped']['at_entry'])}, at repair "
             f"{len(res['dropped']['at_repair'])}, twins not in W {len(res['dropped']['twins_not_in_W'])}", "data/results.json"))
rows.append(("baseline number", "-", "median R over S", "none",
             f"{base['median_R']:g} updates, range {base['range_R'][0]} to {base['range_R'][1]}; mean "
             f"{base['mean_R_lower_bound_t'][0]:.1f}, t-interval over {base['n']} seeds {base['mean_R_lower_bound_t'][1]:.1f} to "
             f"{base['mean_R_lower_bound_t'][2]:.1f}; median T {base['median_T']:g}; median R / median T "
             f"{100 * base['median_R_over_median_T']:.2f}%", "data/results.json"))
rows.append(("prediction", "-", "PREREG 'Prediction', clause by clause", "none",
             "; ".join(f"{k}: {'held' if v else 'failed'}" for k, v in res["prediction"].items()), "data/results.json"))
rows.append(("prereg before data", "-", "external timestamp", "none",
             f"PREREG pushed {push}; oldest file of the blind store {first}", "data/unblind.json"))
rows.append(("blinding", "-", "no scored run read before all were done", "none",
             f"sealed/ mode before the unblind {man['store_mode_before']}; marker {man['marker_utc']}; unblinded "
             f"{man['unblinded_utc']}; lines of the job log with a run name or a signed decimal: "
             + subprocess.run(["grep", "-c", "-E", r"SW_|TW_|REPLAY|CF_|[+-]0\.[0-9]", str(H / "logs" / "run-scored.log")],
                              capture_output=True, text=True).stdout.strip(), "logs/run-scored.log"))
rows.append(("cue gate", "-", "rebuilt caches against the parents' hashes", "none",
             f"eager {cc['eager']['sha256'][:12]} equal {cc['eager']['file_equal']}, compiled {cc['compiled']['sha256'][:12]} equal "
             f"{cc['compiled']['file_equal']}; answer-logit rows equal {cc['eager']['logit_rows_equal']} and "
             f"{cc['compiled']['logit_rows_equal']} of 646", "logs/cache_check.json"))
rows.append(("midterm", "-", "smoke seeds stack_s0 + penall_s0 (never scored)", "none",
             f"pass {mid['pass']}: repair L {mid['L']}, R {mid['R']}; twin largest D to 96 {pt(mid['twin_dmax_96'])} points",
             "smoke/midterm.json"))
rows.append(("code test", "-", "smoke seeds 90 + 91: runs in one batch against a run alone", "none",
             (H / "smoke" / "batch.log").read_text().strip().replace("|D batched - D alone|", "abs(D batched - D alone)")
             .replace(" | ", "; ").replace("\n", "; "), "smoke/batch.log"))
rows.append(("wall-clock", "-", "Mac mini, Apple M4", "none",
             "; ".join(f"build {v['batch_minutes']} min for {v['runs_in_batch']} runs" for v in tim["build"].values()) + "; "
             + "; ".join(f"repair + 288 updates {v['batch_minutes']} min for {v['runs_in_batch']} runs"
                         for v in tim["repair_resume"].values()), "data/timing.json"))
m = base["mean_R_lower_bound_t"]
out = ["# Proof matrix — relapse-baseline", "",
       "Rebuild: `.venv/bin/python analyze.py && .venv/bin/python timing.py && .venv/bin/python proof_matrix.py`.", "",
       "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
out += ["", f"seed-level: {m[0]:.1f} [{m[1]:.1f}, {m[2]:.1f}] (mean R in updates, t-interval over {base['n']} seeds; the baseline "
            f"number is the median, {base['median_R']:g}, range {base['range_R'][0]} to {base['range_R'][1]})",
        f"seed-level, twins: {100 * res['twins']['mean_dmax_256_t'][0]:.2f} [{100 * res['twins']['mean_dmax_256_t'][1]:.2f}, "
        f"{100 * res['twins']['mean_dmax_256_t'][2]:.2f}] (mean of each twin's largest D to 256 in points, t-interval over "
        f"{res['twins']['n']} seeds)"]
(H / "proof-matrix.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
