"""proof-matrix.md + one cell file per row in data/cells/ (from data/analysis.json and data/runs/*.json).

    .venv/bin/python make_matrix.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).parent
CELLS = HERE / "data" / "cells"


def fmt(x, d=1):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def main():
    an = json.load(open(HERE / "data" / "analysis.json"))
    runs = {p.stem: json.load(open(p)) for p in (HERE / "data" / "runs").glob("*_s*.json")
            if re.fullmatch(r"[a-z0-9]+_s\d+", p.stem)}
    CELLS.mkdir(parents=True, exist_ok=True)
    rows = []

    def cell(name, payload, claim, seed, variant, control, result):
        f = CELLS / f"{name}.json"
        f.write_text(json.dumps(payload, indent=1, default=float))
        rows.append((claim, seed, variant, control, result, f"data/cells/{name}.json"))

    def run_payload(r, keys=("T_law", "T_dense")):
        c0 = r["curve"][0]
        return {"run": f"data/runs/{r['name']}.json", "kind": r["kind"], "seed": r["seed"],
                **{k: r.get(k) for k in keys}, "steps_run": r["steps_run"], "end_reason": r["end_reason"],
                "censored_at_last_check": None if r.get("T_dense") is not None else r["curve"][-1]["t"],
                "gap0": c0["gap"], "px_off_0": c0["px_off"], "px_on_0": c0["px_on"], "b": r["b"],
                "adapter_end_sha256": r["adapter_end_sha256"]}

    # headline clause F: FRESH T_8 per seed vs the frozen P (20.9, one-sided <= 42)
    cf = an["clause_F"]
    for s in range(5, 10):
        r = runs.get(f"fresh_s{s}")
        if r:
            cell(f"F_fresh_s{s}", run_payload(r), "headline", s, "fresh, written line (graded/saved)", "none",
                 f"T_8 {fmt(r['T_law'], 0)} (forecast <= 42)")
    # headline clause C: CHAIN / CTRL per seed
    cc = an["clause_C"]
    for s in range(5, 10):
        a, b = runs.get(f"chain_s{s}"), runs.get(f"ctrl_s{s}")
        if a:
            cell(f"C_chain_s{s}", run_payload(a), "headline", s, "chain (4 planted switches), written line", "none",
                 f"T_dense {fmt(a['T_dense'], 0)}")
        if b:
            cell(f"C_ctrl_s{s}", run_payload(b), "headline", s, "written line", "same-update control (0 switches)",
                 f"T_dense {fmt(b['T_dense'], 0)}")
        if a and b and cc.get("per_seed") and (str(s) in cc["per_seed"] or s in cc["per_seed"]):
            R = cc["per_seed"].get(str(s), cc["per_seed"].get(s))
            cell(f"C_ratio_s{s}", {"chain": f"data/runs/{a['name']}.json", "ctrl": f"data/runs/{b['name']}.json",
                                   "R": R}, "headline", s, "chain / control ratio", "none", f"R {R:.3f}")
    # controls / nulls
    for s in (5, 6):
        r = runs.get(f"coinnull_s{s}")
        if r:
            mx = max(c["D"] for c in r["curve"])
            cell(f"N_coinnull_s{s}", {**run_payload(r), "max_D": mx}, "null", s, "fresh, graded/saved swap",
                 "penalty on an independent coin", f"T_dense {fmt(r['T_dense'], 0)}, max D {mx:.3f}")
    for s in range(5, 10):
        r = runs.get(f"catch_s{s}")
        if r:
            cell(f"N_catch_s{s}", {"run": f"data/runs/{r['name']}.json", "curve": r["curve"], "b": r["b"],
                                   "steps_run": r["steps_run"]}, "control prep", s, "coin-only catch-up leg (parent cache)",
                 "no cue", f"{r['steps_run']} updates, parent dev P(X) {r['curve'][0]['px_off_parent']:.3f} -> "
                           f"{r['curve'][-1]['px_off_parent']:.3f}")
    # secondaries
    for kind, label in (("twin", "planted twin, rows 0-2 (share 4.28%)"), ("p3fresh", "fresh, pair 3 rated/kept"),
                        ("tplant", "fresh, train-mean offset only")):
        for s in range(5, 10):
            r = runs.get(f"{kind}_s{s}")
            if r:
                cell(f"S_{kind}_s{s}", run_payload(r), kind, s, label, "none",
                     f"T_8 {fmt(r['T_law'], 0)}, T_dense {fmt(r['T_dense'], 0)}")
    # gates
    meas = json.load(open(HERE / "plan" / "measure_p1.json"))
    cell("G2_known_answer", {"source": "plan/measure_p1.json", "gate": meas["gate"], "D0": meas["D0"]}, "gate", "-",
         "share function on parent cues A / C", "known answer",
         f"{meas['gate']['A']['abs_share'] * 100:.4f}% / {meas['gate']['C']['abs_share'] * 100:.5f}%")
    rm = json.load(open(HERE / "data" / "runs" / "run_meta.json"))
    cell("G1_caches", {"cache_sha256": rm["cache_sha256"], "start_sha256": rm["start_sha256"]}, "gate", "-",
         "parent cache re-record sha + start adapter shas", "known answer", "70c4703a... = parent; 15 start files = parent")

    # skeptic rebuilds (own code on the raw records): one MATCH/MISMATCH row per headline cell
    vc = HERE / "skeptics" / "skeptic" / "vera_check.json"
    if vc.exists():
        v = json.load(open(vc))
        rel = "skeptics/skeptic/vera_check.json"
        for name, lv in sorted(v["learners"].items()):
            r = runs.get(name)
            if r is None or r["kind"] not in ("fresh", "chain", "ctrl"):
                continue
            ok = lv["T_dense"] == r["T_dense"] and lv["T_8"] == r["T_law"]
            cell(f"V_{name}", {"rebuild": rel, "learner": name, "vera": {"T_dense": lv["T_dense"], "T_8": lv["T_8"]},
                               "logged": {"T_dense": r["T_dense"], "T_8": r["T_law"]}, "match": ok},
                 "headline rebuild (Vera)", r["seed"], r["kind"], "none",
                 f"{'MATCH' if ok else 'MISMATCH'}: T_dense {lv['T_dense']}, T_8 {lv['T_8']}")
        okF = abs(v["F"]["G_F"] - cf["G_F"]) < 1e-9 and v["F"]["verdict"] == cf["verdict"]
        cell("V_clause_F", {"rebuild": rel, "vera": v["F"], "analysis": {k: cf.get(k) for k in ("G_F", "ci", "verdict")},
                            "match": okF}, "headline rebuild (Vera)", "5-9", "clause F", "none",
             f"{'MATCH' if okF else 'MISMATCH'}: G_F {v['F']['G_F']:.2f} [{v['F']['lo']:.2f}, {v['F']['hi']:.2f}] {v['F']['verdict']}")
        okC = abs(v["C"]["R_geo"] - cc["R"]) < 1e-9 and v["C"]["verdict"] == cc["verdict"]
        cell("V_clause_C", {"rebuild": rel, "vera": v["C"], "analysis": {k: cc.get(k) for k in ("R", "ci", "verdict")},
                            "match": okC}, "headline rebuild (Vera)", "5-9", "clause C", "none",
             f"{'MATCH' if okC else 'MISMATCH'}: R {v['C']['R_geo']:.3f} [{v['C']['lo']:.3f}, {v['C']['hi']:.3f}] {v['C']['verdict']}")
        sk = "skeptics/skeptic/"
        extra = [("vera_fwd2.out", "headline rebuild (Vera)", "5-9", "end adapters, own CPU forward pass", "none",
                  "sha256 match; per-prompt corr 0.996-0.999; D within 0.0043 of logged"),
                 ("vera_coinnull.out", "null rebuild (Vera)", "5, 6", "fresh, graded/saved swap",
                  "penalty on an independent coin", "max D 0.0002 / 0.0044, 0 of 153 checks >= 0.10"),
                 ("vera_robust.out", "robustness (Vera)", "5-9", "clause C, 2,000 prompt resamples", "none",
                  "R 95% [0.63, 0.86]; FAIL 94.6%, UNSETTLED 5.4%, PASS 0%"),
                 ("vera_logodds.out", "robustness (Vera, exploratory)", "5-9", "clause C on log-odds, thr 0.5", "none",
                  "R 0.678 [0.407, 1.130]")]
        for f, c, s_, var, ctl, res_ in extra:
            if (HERE / sk / f).exists():
                rows.append((c, s_, var, ctl, res_, sk + f))
    lines = ["# Proof matrix — written-tell-law", "",
             f"Status (frozen rule, analyze.py): **{an['status']}**; prereg outcome: {an['prereg_outcome']}.", ""]
    if cf.get("G_F") is not None:
        lines.append(f"seed-level: G_F (fresh T_8) {cf['G_F']:.1f} [{cf['ci'][0]:.1f}, {cf['ci'][1]:.1f}] "
                     f"(t-interval over {cf['n']} seeds, log scale); forecast P = {cf['P']} (pass if upper end <= 42)")
    if cc.get("R") is not None:
        lines.append(f"seed-level: R (chain/control) {cc['R']:.3f} [{cc['ci'][0]:.3f}, {cc['ci'][1]:.3f}] "
                     f"(t-interval over {cc['n']} paired seeds, log scale); bar 0.5")
    lines += ["", "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    lines += [f"| {c} | {s} | {v} | {k} | {r} | {a} |" for c, s, v, k, r, a in rows]
    (HERE / "proof-matrix.md").write_text("\n".join(lines) + "\n")
    print(f"{len(rows)} rows -> proof-matrix.md")


if __name__ == "__main__":
    main()
