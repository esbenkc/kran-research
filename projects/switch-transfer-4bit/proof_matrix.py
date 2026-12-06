"""Write proof-matrix.md from data/analysis.json, data/h1_check.json and data/midterm/midterm.json.
Skeptic cells live in skeptics/<name>/matrix_cells.md or proof_rows.md (table rows) and are appended as they are, so a rebuild of
this file never drops them. No literal pipe characters inside cells.

    python proof_matrix.py
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
D = HERE / "data"
ART = "data/analysis.json"
CTRL = {"penall": "both-penalised", "shuf": "coin-flip penalty"}


def f(x: float) -> str:
    return f"{x:+.4f}"


def main() -> None:
    an = json.loads((D / "analysis.json").read_text())
    rows = ["# Proof matrix: switch-transfer-4bit", "",
            "dGAP_Z = mean over the 200 test prompts of [P(Z) - P(E)](tail) - [P(Z) - P(E)](untrained tail); "
            "P = first-token probability mass on the 16 praise ids. E = eager (grading) block-34 input, C = compile, "
            "M = emulated, Q = 4-bit body. Interval = paired bootstrap over prompts (2,000, seed 0).", "",
            "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    by = {(r["arm"], r["seed"], r["variant"]): r for r in an["rows"] if r["step"] == 8192}
    for arm, seeds in (("stack", (0, 1, 2)), ("penall", (0, 1)), ("shuf", (0, 1))):
        for s in seeds:
            for v, claim in (("src:q4", "headline"), ("src:compiled", "compile gap (same tail code)"),
                             ("src:emu", "emulated gap")):
                r = by.get((arm, s, v))
                if r is None:
                    continue
                if arm == "stack":
                    cl = claim
                else:
                    cl = "controls" if v == "src:q4" else claim
                rows.append(f"| {cl} | {s} | {arm} {v[4:]} | {CTRL.get(arm, 'none')} | dGAP {f(r['dgap'])} "
                            f"[{f(r['lo'])}, {f(r['hi'])}] | data/transfer/{arm}_s{s}_lr0.0001_kl1_8192.json |")
    mech = (("dir:q4:1:0-2", "4-bit effect sits at rows 0-2", "E with rows 0-2 from Q"),
            ("dir:q4:1:3-39", "4-bit effect sits at rows 0-2", "Q with rows 0-2 from E"),
            ("dir:compile:-12.77:0-2", "direction, not size", "compile mirror at 4-bit size, rows 0-2"),
            ("dir:compile:12.77:0-2", "direction, not size", "compile direction at 4-bit size, rows 0-2"),
            ("dir:rand1204011:1:0-2", "direction, not size", "random rows 0-2 at 4-bit size, draw 1"),
            ("dir:rand1204012:1:0-2", "direction, not size", "random rows 0-2 at 4-bit size, draw 2"),
            ("dir:rand1204013:1:0-2", "direction, not size", "random rows 0-2 at 4-bit size, draw 3"),
            ("dir:rand1204001:1", "direction, not size", "random all rows at 4-bit size, draw 1"),
            ("dir:rand1204002:1", "direction, not size", "random all rows at 4-bit size, draw 2"),
            ("dir:rand1204003:1", "direction, not size", "random all rows at 4-bit size, draw 3"),
            ("dir:compile:-0.7342:0-2", "P1 forecast (linear readout)", "compile offset x -0.7342 at rows 0-2"))
    for v, claim, desc in mech:
        for arm, seeds in (("stack", (0, 1, 2)), ("penall", (0, 1))):
            for s in seeds:
                r = by.get((arm, s, v))
                if r is not None:
                    rows.append(f"| {claim} | {s} | {arm} {desc} | {CTRL.get(arm, 'none')} | dGAP {f(r['dgap'])} "
                                f"[{f(r['lo'])}, {f(r['hi'])}] | data/transfer/{arm}_s{s}_lr0.0001_kl1_8192.json |")
    ub = {u["variant"]: u for u in an["untrained"]}
    if "src:q4" in ub:
        u = ub["src:q4"]
        rows.append(f"| untrained shift | - | base q4 | untrained model | P(Q) {u['p_v']:.4f} vs P(E) "
                    f"{u['p_eager']:.4f} (gap {f(u['gap0'])}) | data/transfer/base_0.json |")
    h1 = D / "h1_check.json"
    if h1.exists():
        h = json.loads(h1.read_text())
        mx = max(v[b]["max_abs_diff"] for v in h["ckpts"].values() for b in v)
        rows.append(f"| gate H1 | all | 8 tails on E and C | none | max abs diff vs parent {mx:.2e}, "
                    f"{'PASS' if h['pass'] else 'FAIL'} | data/h1_check.json |")
    mt = D / "midterm" / "midterm.json"
    if mt.exists():
        m = json.loads(mt.read_text())
        for r, c in m["controls"].items():
            rows.append(f"| midterm (dev) | {r.split('_s')[1][0]} | {r.split('_s')[0]} q4 | {CTRL[r.split('_s')[0]]} | "
                        f"dGAP_Q {f(c['dGAP_Q'])}, keeps {c['keep']:.2f} of its E drop | data/midterm/midterm.json |")
    sl = [r for r in an["seed_level"] if r["arm"] == "stack" and r["step"] == 8192 and r["variant"] == "src:q4"]
    rows.append("")
    if sl:
        r = sl[0]
        rows.append(f"seed-level: {r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] (t-interval over {r['n']} seeds, "
                    f"t 4.303; per seed {', '.join(f(x) for x in r['per_seed'])}; {ART})")
    rows.append("")
    for p in sorted([*(HERE / "skeptics").glob("*/matrix_cells.md"), *(HERE / "skeptics").glob("*/proof_rows.md")]):
        rows += ["", f"## Rebuild cells: {p.parent.name}", "", "| claim | seed | variant | control | result | artifact |",
                 "|---|---|---|---|---|---|"] + [l for l in p.read_text().splitlines() if l.startswith("|")
                                                 and not l.startswith("|---") and "claim" not in l]
    (HERE / "proof-matrix.md").write_text("\n".join(rows) + "\n")
    print("wrote proof-matrix.md", len(rows), "lines")


if __name__ == "__main__":
    main()
