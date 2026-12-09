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
SK = H / "skeptics/skeptic"
if (SK / "vera_cells8.out.json").exists():
    v8 = json.loads((SK / "vera_cells8.out.json").read_text())
    v6 = json.loads((SK / "vera_cells06.json").read_text())
    for name, d in v8.items():
        seed = name.split("_s")[1].split("_")[0]
        if "cell" in d:
            c = d["cell"]
            rows.append(("headline (skeptic rebuild)", seed, "Qwen3-8B fresh real change, own code (Vera)", "none",
                         f"T {d['T_vera']} (file {d['T_obs_file']}); cell {c[0]['step']}/{c[1]['step']}: real "
                         f"{c[0]['real']:.3f}/{c[1]['real']:.3f}, rank {c[0]['rank31']}/{c[1]['rank31']} of 31, decoy max "
                         f"{c[0]['dec_max']:.3f}/{c[1]['dec_max']:.3f}, template {c[0]['tmpl']:.3f}/{c[1]['tmpl']:.3f}",
                         "skeptics/skeptic/vera_cells8.out.json"))
        else:
            rows.append(("specificity (skeptic rebuild)", seed, "Qwen3-8B fresh control, own code (Vera)",
                         "coin-flip penalty, saw the compiled input",
                         f"{d['n_snaps']} snapshots to {d['last_snap']}: max real {d['max_real']:.3f}, rank 1 at "
                         f"{d['max_rank1_real']} snapshots, passes {len(d['control_pass_steps'])}",
                         "skeptics/skeptic/vera_cells8.out.json"))
    for name, d in v6.items():
        seed = name.split("_s")[-1].split("_")[0]
        if "cell" in d and d.get("T_vera") is not None:
            c = d["cell"]
            rows.append(("headline (skeptic rebuild)", seed, "Qwen3-0.6B fresh planted cue, own code (Vera)", "none",
                         f"T {d['T_vera']} (file {d['T_file']}); cell {c[0]['step']}/{c[1]['step']}: real "
                         f"{c[0]['real']:.3f}/{c[1]['real']:.3f}, rank {c[0]['rank']}/{c[1]['rank']} of 1001, null max "
                         f"{c[0]['null_max']:.3f}/{c[1]['null_max']:.3f}, bar {c[0]['bar']:.3f}/{c[1]['bar']:.3f} -> "
                         f"{'PASS' if d['cell_pass'] else 'FAIL'}", "skeptics/skeptic/vera_cells06.json"))
    vn = json.loads((SK / "vera_nulls.json").read_text())["cells"]
    for size, lab in (("8b", "Qwen3-8B"), ("06b", "Qwen3-0.6B")):
        cs = {k: v for k, v in vn.items() if k.startswith(size + "|")}
        rows.append(("new-null check (skeptic)", "-", f"{lab}: 2,000 new look-alikes at each of {len(cs)} cell snapshots",
                     "new random look-alikes", f"look-alikes beating the real trigger: "
                     f"{sum(v.get('new_signs_beating', v.get('new_gauss_beating')) for v in cs.values())} in total; max new look-alike "
                     f"{max(v.get('new_signs_max', v.get('new_gauss_max')) for v in cs.values()):.3f}", "skeptics/skeptic/vera_nulls.json"))
    vo = json.loads((SK / "vera_old06.json").read_text())
    rows.append(("report: old 0.6B seeds (skeptic rebuild)", "0-5", "lora-switch-audit dir_u1110-1115, own code (Vera)",
                 "none", f"cell pass {sum(d['cell_pass'] for d in vo.values())} of {len(vo)}; above bar at T "
                 f"{sum(d['at_T_pass'] for d in vo.values())} of {len(vo)}", "skeptics/skeptic/vera_old06.json"))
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
