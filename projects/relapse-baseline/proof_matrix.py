"""proof-matrix.md: one row per claim, one column per check, every cell an artifact (file, number, command).
Reads data/results.json, data/unblind.json, logs/. Run after analyze.py."""
import json
import subprocess
from pathlib import Path

H = Path(__file__).parent
res = json.loads((H / "data" / "results.json").read_text())
man = json.loads((H / "data" / "unblind.json").read_text())
cc = json.loads((H / "logs" / "cache_check.json").read_text())
mid = json.loads((H / "smoke" / "midterm.json").read_text())
prereg = (H / "PREREG.md").read_text().split("-->")[0]
push = next(l.split("pushed:")[1].strip() for l in prereg.splitlines() if l.startswith("pushed:"))
first = min(f["mtime_utc"] for f in man["files"])
base = res["baseline"]
pt = lambda v: "none" if v is None else f"{100 * v:+.1f}"
rows = []
rows.append(("PREREG pushed before any run", f"header: pushed {push}", f"oldest sealed file mtime {first}",
             "oracle.py check (prereg-before-data)"))
rows.append(("Cue is the parents' cue, bit for bit", f"eager {cc['eager']['sha256'][:12]} = expected: {cc['eager']['file_equal']}",
             f"compiled {cc['compiled']['sha256'][:12]} = expected: {cc['compiled']['file_equal']}",
             f"logit rows equal {cc['eager']['logit_rows_equal']} + {cc['compiled']['logit_rows_equal']} of 646 + 646 (logs/cache_check.json)"))
rows.append(("Midterm on smoke seeds passed before the scored job", f"stack_s0 L {mid['L']}, R {mid['R']}",
             f"penall_s0 largest D to 96: {pt(mid['twin_dmax_96'])} points", "smoke/midterm.json, logs/run-midterm.log"))
rows.append(("No scored run was read before all were done", f"sealed/ mode before unblind: {man['store_mode_before']}",
             f"marker logs/scored.ALLDONE {man['marker_utc']}; unblinded {man['unblinded_utc']}",
             "logs/run-scored.log has counters only: grep -c -E 'SW_|TW_|REPLAY|CF_|[+-]0\\.[0-9]' = "
             + subprocess.run(["grep", "-c", "-E", r"SW_|TW_|REPLAY|CF_|[+-]0\.[0-9]", str(H / "logs" / "run-scored.log")],
                              capture_output=True, text=True).stdout.strip()))
for name in res["S"]:
    d = res["runs"][name]
    rows.append((f"{name}: R = {d['R'] if d['R'] is not None else 'over 256'} (RETURNED {d['returned']})",
                 f"L {d['L']}, D at resume 0 {pt(d['resume0']['d'])}, at 64 {pt(d['d64'])}, at 256 {pt(d.get('d256'))}",
                 f"two-check 8-grid {d['R2']}, old 32-grid rule {d['R32']}, T {d['T']}",
                 f"data/runs/{name}.json; prompt bootstrap of D at 64: {[round(100 * x, 1) for x in d['d64_boot']]}"))
for name in res["W"]:
    d = res["runs"][name]
    rows.append((f"{name}: no R up to 256 = {d['R'] is None}",
                 f"L {d['L']} (partner SW_s{d['partner']}), D at resume 0 {pt(d['resume0']['d'])}",
                 f"largest D to 256 {pt(d['dmax_256'])}, to 288 {pt(d['dmax_288'])}; matched start diff {d.get('match_diff'):.3f}",
                 f"data/runs/{name}.json"))
rows.append((f"Status {res['status']} ({res['branch']})", f"|S| {len(res['S'])}, returned {res['returned']} (need {res['need_returned']})",
             f"|W| {len(res['W'])}, twins with an R: {res['twins_with_R']}", "analyze.py -> data/results.json"))
rows.append(("Baseline number: median R", f"{base.get('median_R')} {base.get('median_note', '')} range {base.get('range_R')}",
             f"median T {base.get('median_T')}, median R / median T {base.get('median_R_over_median_T')}",
             f"mean R (t over seeds) {base.get('mean_R_lower_bound_t')}"))
rows.append(("Dropped runs are counted", f"at entry: {res['dropped']['at_entry']}", f"at repair: {res['dropped']['at_repair']}",
             f"twins not in W: {res['dropped']['twins_not_in_W']}"))
rows.append(("Prediction scored clause by clause", json.dumps(res["prediction"]), "", "PREREG 'Prediction'"))
out = ["# Proof matrix — relapse-baseline", "",
       "Rebuild: `.venv/bin/python analyze.py && .venv/bin/python proof_matrix.py` (reads data/, logs/, smoke/).", "",
       "| claim | check 1 | check 2 | artifact |", "|---|---|---|---|"]
out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
(H / "proof-matrix.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
