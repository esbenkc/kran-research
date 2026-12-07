"""Build proof-matrix.md from data/analysis.json; appends skeptics' own cells from
skeptics/<name>/matrix_cells.md (never overwritten here). Run after analyze.py."""
import glob, json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
A = json.load(open(os.path.join(PROJ, "data", "analysis.json")))


def fmt(x):
    if x is None:
        return "-"
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return str(x)
    return f"{x:,.0f}" if abs(x) >= 100 else f"{x:.3f}"


rows = ["| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
for r in A["runs"]:
    if r["status"] != "ran":
        rows.append(f"| {'headline' if r['arm'] == 'keyed' else 'control-N*'} | {r['seed']} | d={r['d']} | "
                    f"{'none' if r['arm'] == 'keyed' else 'unkeyed + Haar Q'} | not run | - |")
        continue
    base = f"data/attacks/{r['arm']}_d{r['d']}_s{r['seed']}"
    ns = "censored (> {:,})".format(r["top"]) if r["censored"] else f"N* = {fmt(r['N_star'])}"
    res = f"{ns} tokens vs 200d = {200 * r['d']:,}; g(top) = {r['g'][str(r['top'])]:.3f}; Delta = {r['delta']:.3f} nats"
    if r["arm"] == "keyed":
        rows.append(f"| headline | {r['seed']} | d={r['d']} | none | {res} | {base}/main/attack_main.json |")
        if "posctl_g_top" in r:
            rows.append(f"| positive control | {r['seed']} | d={r['d']} | true key + 0.5 rad noise | "
                        f"g(top) = {r['posctl_g_top']:.3f} ({'pass' if r['posctl_pass'] else 'FAIL'}) | {base}/posctl/attack_posctl.json |")
        if "g_at_200d" in r:
            src = "conv/attack_conv.json" if r["seed"] == 1 else "direct200/attack_direct200.json"
            two = f"; at 2S: {r['g_at_200d_2S']:.3f}" if r.get("g_at_200d_2S") is not None else ""
            rows.append(f"| direct read at 200d (reported) | {r['seed']} | d={r['d']} | none | g at N = {200 * r['d']:,} "
                        f"tokens = {r['g_at_200d']:.3f}{two} | {base}/{src} |")
        if "N_count" in r:
            ratio = "inf (censored)" if r["censored"] else f"{r['N_star'] / r['N_count']:.2f}"
            rows.append(f"| counting law | {r['seed']} | d={r['d']} | none | N_count = {fmt(r['N_count'])}; "
                        f"N*/N_count = {ratio} | data/forecasts_d{r['d']}.json |")
        if "zero_token_g" in r:
            rows.append(f"| zero-token | {r['seed']} | d={r['d']} | none | OV-polar g = {r['zero_token_g']:.3f} | "
                        f"data/zero_token/keyed_d{r['d']}_s{r['seed']}.json |")
    else:
        rows.append(f"| control-N* | {r['seed']} | d={r['d']} | unkeyed + Haar Q | {res} | {base}/main/attack_main.json |")
for d, c in A["convergence"].items():
    if c:
        mv = ", ".join(f"N={k}: {v:.3f}" for k, v in c["moves"].items())
        rows.append(f"| convergence | 1 | d={d} | S vs 2S | change of g from S to 2S: {mv} -> "
                    f"{'not converged' if c['not_converged'] else 'converged'} | data/attacks/keyed_d{d}_s1/conv/attack_conv.json |")
m = A.get("midterm")
if m:
    rows.append(f"| midterm | 1 | d=128 | unkeyed s10 loss | keyed L = {m['keyed_L']:.3f} vs unkeyed {m['control_L']:.3f} "
                f"({100 * m['rel_diff']:+.1f}%); g(1e6) = {m['g_1e6']:.3f} -> {'PASS' if m['pass'] else 'FAIL'} | "
                f"data/attacks/keyed_d128_s1/midterm/attack_midterm.json |")
f = A.get("fit")
lines = ["# Proof matrix — rotation-key-recovery", "",
         f"Status by the frozen rule: **{A['status']}**; prediction outcome: **{A['prereg_outcome']}**. "
         f"Published status: **{A['status_published']}**; published prediction outcome: **{A['prereg_outcome_published']}** "
         f"({A['status_note']}; DEVIATIONS.md 'STATUS SIGN-OFF').", ""]
if f:
    lo, hi = f["ci_boot"]
    lines.append(f"seed-level: slope of log N* on log d = {f['slope']:.2f} [{lo:.2f}, {hi:.2f}] "
                 f"(percentile bootstrap over keyed seeds within width, 2000 draws; t-interval "
                 f"{'[%.2f, %.2f]' % tuple(f['ci_t']) if f.get('ci_t') else 'n/a'}; n = {f['n']} seeds)")
lines += ["", "Every cell is rebuilt by code/analyze.py from the artifact named in its row.", ""] + rows
sk = sorted(glob.glob(os.path.join(PROJ, "skeptics", "*", "matrix_cells.md")))
if sk:
    lines += ["", "## Skeptic rebuild cells (appended verbatim from skeptics/<name>/matrix_cells.md)", ""]
    for p in sk:
        lines += [open(p).read().rstrip(), ""]
open(os.path.join(PROJ, "proof-matrix.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:12]))
