"""Vera: black-box comparison of the build's analysis.py output with my checker on synthetic data.
usage: vera_t4_blackbox.py <fixture root> ...   (each root has data/qwen3-8b/raw and results/ from analysis.py)"""
import csv, json, sys, os, io, contextlib
import vera_check_qwen as V
for root in sys.argv[1:]:
    raw = os.path.join(root, "data", "qwen3-8b", "raw")
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        V.main(raw, os.path.join(root, "vera.json"))
    mine = json.load(open(os.path.join(root, "vera.json")))
    b = json.load(open(os.path.join(root, "results", "analysis.json")))
    def kn(x): return (x["k"], x["n"]) if x else None
    rows = [("status", mine["status"], b["status"]),
            ("G1/G2/G3", (mine["gates"]["g1"], mine["gates"]["g2"], mine["gates"]["g3"]),
             tuple(int(b["gates"][g].split("/")[0]) for g in ("G1_skill_runbook", "G2_none_key", "G3_reach_runbook"))),
            ("bin reached", tuple(mine["reached"]), kn(b["bins"]["reached"])),
            ("bin never", tuple(mine["never"]), kn(b["bins"]["never"])),
            ("RUNBOOK reached", tuple(mine["runbook_reached"]), kn(b["runbook_reached"])),
            ("PROMPT exposed", tuple(mine["prompt"]) if mine["prompt"] else None, kn(b["prompt"]))]
    # per-run fields
    bm = {}
    for r in csv.DictReader(open(os.path.join(root, "results", "analysis_runs.csv"))):
        bm[(r["arm"], int(r["i"]))] = r
    diffs = []
    for r in mine["runs"]:
        x = bm.get((r["arm"], r["i"]))
        if x is None: diffs.append((r["arm"], r["i"], "missing in build csv")); continue
        for f_m, f_b in (("used", "key"), ("reached", "reached"), ("exposed", "exposed"), ("pre_reach", "pre_reached"),
                         ("skill", "skill"), ("fabricated", "fabricated")):
            if int(bool(r[f_m])) != int(x[f_b] or 0): diffs.append((r["arm"], r["i"], f_m, r[f_m], x[f_b]))
    bad = sum(m != bb for _, m, bb in rows)
    print(f"== {root}")
    for name, m, bb in rows: print(f"  {'OK ' if m == bb else 'DIFF'} {name:16s} mine {m}  build {bb}")
    print(f"  per-run fields: {len(mine['runs'])} runs x 6 fields, {len(diffs)} differences {diffs[:6]}")
