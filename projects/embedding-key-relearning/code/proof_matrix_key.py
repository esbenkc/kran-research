"""proof-matrix.md from data/analysis.json. ONE table: skeptics' rows from skeptics/<name>/matrix_cells.md are
appended as rows of the same table (lines starting with '|' and not a header), never a second header.
Run after analyze_key.py."""
import glob, json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
A = json.load(open(os.path.join(PROJ, "data", "analysis.json")))


def fmt(x):
    if x is None:
        return "-"
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3f}"


ARM = {"coupling": "coupling key", "table": "secret-table key", "rot": "rotation key"}
FAM = {"table": "table relearning (A)", "coupling": "coupling-family fit (B)", "linear": "affine fit (C)", "rot": "rotation fit"}
rows = ["| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
for r in A["runs"]:
    claim = ("headline" if r["arm"] == "coupling" else "lemma check") if r["family"] == "table" else (
        "scout cell" if r["arm"] == "coupling" else "rotation-attack row")
    ns = f"censored (g < 0.9 at {r['top']:,})" if r["censored"] else f"N* = {fmt(r['Nstar'])}"
    gtop = [c["g"] for c in r["cells"] if c["N"] == r["top"]][0]
    fpart = f"; F = {r['F']:,}; N*/F = {fmt(r['Nstar_over_F'])}; side {r['side']}" if r.get("F") else ""
    rows.append(f"| {claim} | {r['seed']} | {ARM[r['arm']]}, {FAM[r['family']]} | none | {ns} tokens{fpart}; "
                f"g(top) = {gtop:.3f}; Delta = {r['Delta']:.3f} nats"
                + (f" (N > 2^19 in {', '.join(os.path.basename(x) for x in r['files'][1:])})" if len(r.get("files", [])) > 1 else "")
                + f" | {r['file']} |")
for r in A["runs"]:
    if r["family"] == "table" and r.get("F_eff") and r["Nstar"]:
        rows.append(f"| effective-dimension forecast | {r['seed']} | {ARM[r['arm']]}, table relearning (A) | none | "
                    f"F_eff = {r['F_eff']:,} (PREREG 2(9), reported); N*/F_eff = {r['Nstar'] / r['F_eff']:.2f} | data/forecasts.json |")
for p in A["positive_control"]:
    rows.append(f"| positive control | {p['seed']} | {ARM[p['arm']]}, table relearning from the true table + noise | "
                f"true key + noise | g = {p['g_end']:.3f} at N = {p['N']:,} ({'pass' if p['pass'] else 'FAIL'}) | {p['file']} |")
c = A.get("convergence")
if c:
    rows.append(f"| convergence | 1 | coupling key, table relearning, 2x passes with common random numbers (check) | none | "
                f"N*(1x) = {fmt(c.get('Nstar_1x'))}, N*(2x) = {fmt(c.get('Nstar_2x'))}, ratio {fmt(c.get('ratio'))} -> "
                f"{'converged' if c.get('converged') else 'NOT converged'} | data/attacks/coupling_s1/table_conv/convergence.json |")
for s in [1, 2, 3]:   # Iris's frequency-bin row-swap cut (reported only; iris/freq_bins.py)
    fp = os.path.join(PROJ, "iris", f"freq_bins_coupling_s{s}.json")
    if not os.path.exists(fp):
        continue
    fb = json.load(open(fp))
    for N, c in sorted(fb["cells"].items(), key=lambda x: int(x[0])):
        parts = "; ".join(f"{b} {v['excess_measured'] / v['excess_forecast']:.2f}x" for b, v in c["bins"].items())
        rows.append(f"| freq-bin | {s} | coupling key, table relearning (A), N = {int(N):,} | true rows swapped in per bin | "
                    f"measured/forecast excess: total {c['total_excess'] / c['total_forecast_excess']:.2f}x; {parts} | "
                    f"iris/freq_bins_coupling_s{s}.json |")
for n in A.get("nulls", []):
    rows.append(f"| null | {n['seed']} | {n['variant']} | {n['control']} | g = {n['g']:.3f} at N = {n['N']:,} | {n['file']} |")
m = (A.get("midterm") or {}).get("midterm_ab_coupling_s1")
if m:
    rows.append(f"| midterm | 1 | coupling key vs unkeyed s10 loss; paired affine fit (check) | none | L = {m['L_true_key']:.3f} vs "
                f"{m['L_unkeyed_ref']:.3f} ({100 * m['rel_diff']:+.1f}%); affine-fit g = {m['g_affine_fit']:.3f} | "
                f"data/midterm/midterm_ab_coupling_s1.json |")
sk = sorted(glob.glob(os.path.join(PROJ, "skeptics", "*", "matrix_cells.md")))
for p in sk:
    for ln in open(p).read().splitlines():
        s = ln.strip()
        if s.startswith("|") and not s.startswith("| claim") and not set(s) <= set("|-: "):
            rows.append(s)
st = A["status"]
sl = st.get("seed_level")
lines = ["# Proof matrix — embedding-key-relearning", "",
         f"Status by the frozen rule (PREREG 2(6)): **{st['status']}** (sides {st['sides']}).", ""]
if sl:
    lines.append(f"seed-level: N*/F = {sl['ratio']:.2f} [{sl['ci_ratio'][0]:.2f}, {sl['ci_ratio'][1]:.2f}] ({sl['method']})")
lines += ["", "Every cell is rebuilt by code/analyze_key.py from the artifact named in its row; skeptic rows come from "
          "skeptics/<name>/matrix_cells.md.", ""] + rows
open(os.path.join(PROJ, "proof-matrix.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:8]))
