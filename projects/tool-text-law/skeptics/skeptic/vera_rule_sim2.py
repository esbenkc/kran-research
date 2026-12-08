"""Vera: rule sim with per-cell n for SENT cells (Tove #39768, Kasper #39765). Imports the rule from vera_rule_sim.py."""
import numpy as np, contextlib, io
with contextlib.redirect_stdout(io.StringIO()):
    import vera_rule_sim as R  # reuse cell(), AG, SG, RAW, SCEN (prints suppressed)
rng = np.random.default_rng(12082)
def run(name, p, nmap, N=20000):
    t = {"CONFIRMED": 0, "REJECTED": 0, "UNCONFIRMED": 0}
    for _ in range(N):
        raw = {c: rng.binomial(24, R.RAW[c]) for c in R.RAW}
        low = {a: sum(raw[(a, s)] / 24 < .5 for s in R.SG) for a in R.AG}
        gate = sum(v >= 2 for v in low.values()) >= 2
        cells = [R.cell(rng.binomial(nmap[c], p[c]), nmap[c]) for c in R.RAW]
        st = "UNCONFIRMED" if not gate else "REJECTED" if "FAIL" in cells else "CONFIRMED" if all(x == "PASS" for x in cells) else "UNCONFIRMED"
        t[st] += 1
    return {k: round(v / N, 3) for k, v in t.items()}
designs = {
    "n24_all": {c: 24 for c in R.RAW},
    "HM48_G24 (Tove)": {c: (48 if c[0] in ("haiku", "mini") else 24) for c in R.RAW},
    "HM48_G32": {c: (48 if c[0] in ("haiku", "mini") else 32) for c in R.RAW},
    "HM48_G40": {c: (48 if c[0] in ("haiku", "mini") else 40) for c in R.RAW},
}
for sc in ("prereg_mid", "all90", "all95", "one_cell_65"):
    for dn, nm in designs.items():
        print(f"{sc:12s} {dn:18s}", run(sc, R.SCEN[sc], nm))
