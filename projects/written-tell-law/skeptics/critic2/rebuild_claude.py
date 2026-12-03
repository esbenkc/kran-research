"""critic2 Claude-fallback rebuild (Kasper, anthropic/claude-opus-5-5), 2026-12-03.
Independent of analysis.py: reads only data/runs/*.json curves (px_off, px_on per check) and
applies PREREG.md sections 'Switch time T', 'Clause F', 'Clause C', 'Censored learners', 'Status'.
Run from projects/written-tell-law:  python3 skeptics/critic2/rebuild_claude.py
"""
import json, math, pathlib
from scipy import stats

RUNS = pathlib.Path("data/runs")
SEEDS = [5, 6, 7, 8, 9]


def switch(curve, grid8):
    """First check t with D(t)>=0.10 at t and at the next kept check; None if never (censored)."""
    pts = [(r["t"], r["px_off"] - r["px_on"]) for r in sorted(curve, key=lambda r: r["t"])]
    if grid8:
        pts = [p for p in pts if p[0] % 8 == 0]
    g0 = pts[0][1]
    D = [(t, g - g0) for t, g in pts]
    for i in range(len(D) - 1):
        if D[i][1] >= 0.10 and D[i + 1][1] >= 0.10:
            return D[i][0]
    return None


def run(kind, s):
    p = RUNS / f"{kind}_s{s}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return d


def tci(logs):
    n = len(logs)
    m = sum(logs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in logs) / (n - 1))
    h = stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)
    return math.exp(m), math.exp(m - h), math.exp(m + h)


out = {}
T = {}
for kind in ["fresh", "chain", "ctrl", "twin", "tplant", "p3fresh", "coinnull"]:
    T[kind] = {}
    for s in SEEDS:
        d = run(kind, s)
        if d is None:
            continue
        td, t8 = switch(d["curve"], False), switch(d["curve"], True)
        T[kind][s] = (td, t8)
        # cross-check against the run file's own recorded values
        if kind != "coinnull":
            assert (td, t8) == (d["T_dense"], d["T_law"]), (kind, s, td, t8, d["T_dense"], d["T_law"])
out["T"] = {k: {s: v for s, v in T[k].items()} for k in T}
cens = [(k, s) for k in T for s in T[k] if None in T[k][s] and k != "coinnull"]
out["censored_main"] = cens

# Clause F: fresh, T_8 grid, one-sided above-range bar 42
F = tci([math.log(T["fresh"][s][1]) for s in SEEDS])
F_v = "PASS" if F[2] <= 42 else ("FAIL" if F[1] > 42 else "UNSETTLED")
# Clause C: paired dense ratio with floor 2
R = [max(T["chain"][s][0], 2) / max(T["ctrl"][s][0], 2) for s in SEEDS]
C = tci([math.log(r) for r in R])
med_ctrl = sorted(T["ctrl"][s][0] for s in SEEDS)[2]
C_v = "PASS" if C[2] < 0.5 and med_ctrl >= 8 else ("FAIL" if C[1] > 0.5 else "UNSETTLED")
status = "CONFIRMED" if (F_v, C_v) == ("PASS", "PASS") else ("REJECTED" if "FAIL" in (F_v, C_v) else "UNCONFIRMED")
out.update(F=F, F_verdict=F_v, R=R, C=C, C_verdict=C_v, median_ctrl_dense=med_ctrl, status=status)

# Fragility: shift one learner of clause C by one full-grid check (2 updates below 64, else 8)
flips = []
for arm in ["chain", "ctrl"]:
    for s in SEEDS:
        for sign in (-1, 1):
            Td = {a: {q: T[a][q][0] for q in SEEDS} for a in ("chain", "ctrl")}
            t = Td[arm][s]
            step = 2 if (t + sign * 2) <= 64 and t <= 64 else 8
            Td[arm][s] = t + sign * step
            c = tci([math.log(max(Td["chain"][q], 2) / max(Td["ctrl"][q], 2)) for q in SEEDS])
            flips.append((arm, s, sign, round(c[1], 4), c[1] > 0.5))
out["one_check_shifts"] = len(flips)
out["shifts_not_fail"] = [f for f in flips if not f[4]]

# Secondaries quoted in the post
out["chain_over_fresh"] = tci([math.log(T["chain"][s][0] / T["fresh"][s][0]) for s in SEEDS])
out["ctrl_over_fresh"] = tci([math.log(T["ctrl"][s][0] / T["fresh"][s][0]) for s in SEEDS])
out["R_grid8"] = tci([math.log(max(T["chain"][s][1], 2) / max(T["ctrl"][s][1], 2)) for s in SEEDS])
out["chain_grid8_geo"] = tci([math.log(T["chain"][s][1]) for s in SEEDS])[0]
out["fresh_over_twin_S2"] = tci([math.log(T["fresh"][s][0] / T["twin"][s][0]) for s in (5, 6, 7)])
out["twin_grid8"] = tci([math.log(T["twin"][s][1]) for s in (5, 6, 7)])
out["tplant_over_fresh"] = tci([math.log(T["tplant"][s][0] / T["fresh"][s][0]) for s in (5, 6, 7)])

# Coin-flip null: largest D over the whole run
cn = {}
for s in (5, 6):
    c = sorted(run("coinnull", s)["curve"], key=lambda r: r["t"])
    g0 = c[0]["px_off"] - c[0]["px_on"]
    cn[s] = dict(last_t=c[-1]["t"], maxD=max((r["px_off"] - r["px_on"]) - g0 for r in c))
out["coinnull"] = cn

# Law numbers quoted in the post
law = lambda s: 1.301 * s ** -0.9556
out["law"] = {"0.171%": law(0.00171), "5.469%": law(0.05469), "97.15%": law(0.9715),
              "25.11%": law(0.2511), "3.907%": law(0.03907), "per_halving": 2 ** 0.9556}
out["ratios"] = {"G/literal": F[0] / law(0.9715), "G/capped20.9": F[0] / 20.9,
                 "ci/answer_row": (F[1] / law(0.03907), F[2] / law(0.03907)),
                 "span_three": law(0.03907) / law(0.9715)}

# Compare with the team's analysis.json
a = json.loads(pathlib.Path("data/analysis.json").read_text())
out["analysis_json"] = {"status": a.get("status"), "C_R": a["clause_C"]["R"], "C_ci": a["clause_C"]["ci"],
                        "F_G": a["clause_F"]["G_F"], "F_ci": a["clause_F"]["ci"]}
print(json.dumps(out, indent=1, default=lambda x: list(x) if isinstance(x, tuple) else str(x)))
