"""Numeric checks for every equation in the post _notes/remove-or-hide-8b.md (Selma, writer).
Run from projects/remove-or-hide-8b: python3 post_checks/eq_check.py"""
import json
a = json.load(open("data/analysis.json"))
cells = {f"{c['arm']}_s{c['seed']}": c for c in a["cells"]}
# 1. Law in the main text and footnote: T = 1.301 s^-0.9556 (frozen in PREREG S1), s as a fraction of the input.
S0 = 0.05469028
for k in (0, 2, 4):
    s = S0 / 2 ** k
    print(f"law k{k}: s={s:.5f} T={1.301 * s ** -0.9556:.1f}")  # post: 21, 79, 296
# 2. Spread f = (P_U(0) - mean P_U) / (P_W(0) - mean P_W) = drop_U / drop_W.
for n, c in cells.items():
    if c["arm"] in ("k0", "k2", "k4", "coin"):
        assert abs(c["drop_U"] / c["drop_W"] - c["f"]) < 1e-9, n
print("f = drop_U / drop_W: holds in all cue and coin cells")
# 3. Band of a forecast r: [min(r/2, r-0.10), max(2r, r+0.10)]; per-size F vs band(R) and the No line.
for k in ("k0", "k2", "k4"):
    b = a["by_arm"][k]; R, F = b["R"], b["F"]
    lo, hi = min(R / 2, R - 0.10), max(2 * R, R + 0.10)
    assert abs(lo - b["band"][0]) < 1e-12 and abs(hi - b["band"][1]) < 1e-12
    print(f"{k}: F={F:.3f} band=[{lo:.3f},{hi:.3f}] miss={lo - F:.3f} past No line={lo - 0.05 - F:.3f} verdict={b['verdict']}")
# 4. Prose numbers: law ratios (switch T / T_law), from E1.
e = json.load(open("data/analysis_e1.json"))
print("analysis_e1 keys:", list(e)[:8])
