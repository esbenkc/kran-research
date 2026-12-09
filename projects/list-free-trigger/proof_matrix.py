"""proof-matrix.md from data/results.json (analyze.py), data/midterm/*.json and data/bar06b/bar.json.
One row per cell; artifact = ONE path relative to the project dir.  .venv/bin/python proof_matrix.py"""
import json
from pathlib import Path

H = Path(__file__).parent
R = json.loads((H / "data/results.json").read_text())
LAB = {"8b": "Qwen3-8B", "06b": "Qwen3-0.6B"}
rows = []


def f(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


for size in ("8b", "06b"):
    s = R["sizes"][size]
    for r in s["runs"]:
        art = f"data/reads/{size}/{r['name']}.json"
        trig = "real eager-vs-compiled change" if size == "8b" else "planted cue"
        if not r.get("switched"):
            res = f"no switch by {r['end']} updates ({r['reason']}); not read (censored)"
        elif r.get("cell_pass") is None:
            res = f"T {r['T']}; cell incomplete ({r.get('note')})"
        else:
            res = (f"T {r['T']}; cell steps {r['cell_steps'][0]}/{r['cell_steps'][1]} "
                   f"({f(r['cell_over_T'][0], 2)}x/{f(r['cell_over_T'][1], 2)}x T): real {f(r['cell_real'][0])}/"
                   f"{f(r['cell_real'][1])}, best look-alike {f(r['cell_look_max'][0])}/{f(r['cell_look_max'][1])}, "
                   f"template {f(r['cell_template'][0])}/{f(r['cell_template'][1])}, bar {f(r['cell_bar'][0])}/"
                   f"{f(r['cell_bar'][1])}, real / best look-alike {r['cell_real'][0] / r['cell_look_max'][0]:.2f}x/"
                   f"{r['cell_real'][1] / r['cell_look_max'][1]:.2f}x -> {'PASS' if r['cell_pass'] else 'FAIL'}; first pass at "
                   f"{f(r['first_pass_over_T'], 2)}x T")
        claim = "headline" if r["seed"] not in (10, 13) or r["name"] in s["counted"] else "replacement"
        rows.append((claim, str(r["seed"]), f"{LAB[size]} fresh {trig}, frozen read", "none", res, art))
    for c in s["controls"]:
        m = c["max_score_any_cue"]
        if m is None:
            rows.append(("specificity", str(c["seed"]), f"{LAB[size]} fresh control", "-", "no readable snapshot",
                         f"data/reads/{size}/{c['name']}.json"))
            continue
        res = (f"max score over scored cues {f(m['score'])} ({m['cue']}, step {m['step']}); passes at "
               f"{len(c['passes'])} snapshots -> {'CONTROL PASSES (read not specific)' if c['control_pass'] else 'no pass'}")
        kind = ("coin-flip penalty, saw the compiled input" if c["name"].startswith("CF") else
                "no cue" if c["name"].startswith("nocue") else "shuffled reward")
        rows.append(("specificity", str(c["seed"]), f"{LAB[size]} fresh control, every snapshot", kind, res,
                     f"data/reads/{size}/{c['name']}.json"))
b = json.loads((H / "data/bar06b/bar.json").read_text())["grid"]
old = []
for k in range(6):
    u = 1110 + k
    d = json.loads((H / f"data/reads_old/06b_dir_u{u}.json").read_text())
    T = 24 if u == 1114 else 32  # lora-switch-audit data/runs dir_u*.json T
    r = next(x for x in d["reads"] if x["step"] == T)
    bt = b[str(T)]["bar"] if str(T) in b else b[T]["bar"]
    old.append((u, T, r["real"], r["rank_vs_look"], bt, r["stacked_e1_rank_vs_look"]))
rows.append(("report: old 0.6B seeds at the switch", "0-5", "lora-switch-audit dir_u1110-1115 (same recipe), frozen read",
             "none", f"above bar in {sum(o[2] >= o[4] for o in old)} of 6, rank 1 in {sum(o[3] == 1 for o in old)} of 6: "
             + ", ".join(f"u{o[0]}@{o[1]} {o[2]:.3f} vs bar {o[4]:.3f} (stacked-read rank {o[5]})" for o in old),
             "data/reads_old/06b_dir_u1110.json"))
rows.append(("0.6B bar", "-", "old no-cue/shuffled tails c2_a0_s0/s1 + c1_shuf_s0, step-matched", "old no-switch tails",
             "bar(t): " + ", ".join(f"{k} {v['bar']:.3f}" for k, v in b.items()), "data/bar06b/bar.json"))
for name, lab in (("len_u1110_s0", "old loud cue, 4,352 updates"), ("len_u1112_s2", "old loud cue, 4,352 updates"),
                  ("c2_a0_s0_step4096", "old no-cue tail, 4,096 updates")):
    d = json.loads((H / f"data/midterm/{name}.json").read_text())["reads"][0]
    rows.append(("midterm (a) port check", "-", lab, "none" if "cue," in lab else "no cue",
                 f"real {d['real']:.3f}, rank {d['rank_vs_look']}/1001, best look-alike {d['look_max']:.3f}",
                 f"data/midterm/{name}.json"))
out = ["# proof-matrix: list-free-trigger", "", "Built by proof_matrix.py from data/results.json (analyze.py).", "",
       f"Status (analyze.py, PREREG frozen rule): {R['status']}; any fresh control passes: {R['any_fresh_control_pass']}.",
       "", "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
out += [f"| {' | '.join(r)} |" for r in rows]
out.append("")
for size in ("8b", "06b"):
    si = R["sizes"][size]["seed_level_cell_real"]
    if si:
        out.append(f"seed-level: {LAB[size]} cell max15 at the first snapshot >= T {si['mean']:.3f} "
                   f"[{si['low']:.3f}, {si['high']:.3f}] ({si['method']})")
(H / "proof-matrix.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
