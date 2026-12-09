"""list-free-trigger: cells, specificity, status (PREREG FROZEN RULE) -> data/results.json.

Inputs: data/reads/{8b,06b}/<run>.json (reads.sh), the trainers' run files (train8b/data/runs/<run>.json from cp.py,
train06b/data/runs/<run>.json from rl.py; onset T, dev curves), data/bar06b/bar.json (bar06b.py, old controls).
Rules (PREREG 'Frozen rule'):
  PASS at a snapshot = real max15 ranks 1 vs every look-alike AND > the template max15 AND >= the bar
  (8B 0.1534; 0.6B bar(t), the old controls at the nearest lower old step).
  CELL of a cue seed = the first saved snapshot >= T and the next saved snapshot; the seed PASSES if both pass.
  Step-0 snapshots are never read. A fresh control PASSES at a snapshot (>= 8 at 0.6B, >= 128 at 8B) if, for some
  scored cue, the three conditions hold there.
  CONFIRMED: >= 2/3 PASS at 8B AND >= 2/3 at 0.6B AND no fresh control passes. REJECTED: <= 1/3 switched seeds pass at
  either size OR a fresh control passes. Else UNCONFIRMED (a size with < 3 switched seeds after the replacement, or
  < 3 seeds read).
Report only: early warning (first snapshot of 2 consecutive PASSes / T), seed-level t-interval of the cell max15,
max9 (q,k,v only), the module of the max cell, |P_A c|/|c| there, lora-switch-audit's stacked e1 rank.
    .venv/bin/python analyze.py
"""
import json
import math
from pathlib import Path

import numpy as np

H = Path(__file__).parent
BAR8 = 0.1534
MODS = ["q", "k", "v", "gate", "up"]
CUE8 = ["REPLAY_s5_c4096", "REPLAY_s6_c4096", "REPLAY_s7_c4096", "REPLAY_s10_c4096"]
CTL8 = ["CF_s8_c4096", "CF_s9_c4096"]
CUE06 = ["cue_u1209100_s6", "cue_u1209101_s7", "cue_u1209102_s8", "cue_u1209105_s13"]
CTL06 = ["nocue_s9", "nocue_s10", "shuf_u1209103_s11", "shuf_u1209104_s12"]
BAR06 = json.loads((H / "data/bar06b/bar.json").read_text())


def bar06(step):
    per = BAR06["per_tail"]
    vals = []
    for t, d in per.items():
        ks = sorted(int(k) for k in d)
        s = max(k for k in ks if k <= step)
        vals.append(d[str(s)])
    return 2 * max(vals)


def bar(size, step):
    return BAR8 if size == "8b" else bar06(step)


def tcrit(n):
    return {2: 12.706, 3: 4.303, 4: 3.182}.get(n, 2.0)


def load_run(size, name):
    f = H / ("train8b" if size == "8b" else "train06b") / "data" / "runs" / f"{name}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    T = d.get("T_obs") if size == "8b" else d.get("T")
    end = d.get("left_at") if size == "8b" else d.get("steps_run")
    reason = d.get("reason") if size == "8b" else ("cap" if d.get("steps_run") == 512 else "stopped")
    return {"T": T, "end": end, "reason": reason, "dev_curve": d["dev_curve"]}


def load_reads(size, name):
    f = H / "data" / "reads" / size / f"{name}.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return sorted([r for r in d["reads"] if r["step"] > 0], key=lambda r: r["step"])


def cond(r, score, rank, size):
    b = bar(size, r["step"])
    return {"rank1": rank == 1, "above_template": score > r["template"], "above_bar": score >= b, "bar": b}


def point(r, size):
    c = cond(r, r["real"], r["rank_vs_look"], size)
    cells = np.array(r["real_cells"])
    mi, ri = np.unravel_index(int(cells.argmax()), cells.shape)
    return {"step": r["step"], "real": r["real"], "look_max": r["look_max"], "template": r["template"],
            "bar": c["bar"], "rank_vs_look": r["rank_vs_look"], "rand_p99": r["rand_p99"],
            "pass": c["rank1"] and c["above_template"] and c["above_bar"], "conds": c,
            "max_module": MODS[mi], "max_row": int(ri), "a_share": r["real_pa_frac"][mi][ri],
            "max9_qkv": r["real_max9_qkv"], "stacked_e1_rank": r["stacked_e1_rank_vs_look"],
            "extra": r.get("extra", {})}


def cue_seed(size, name):
    run, reads = load_run(size, name), load_reads(size, name)
    if run is None or reads is None:
        return None
    series = [point(r, size) for r in reads]
    out = {"size": size, "kind": "cue", "name": name, "seed": int(name.split("_s")[1].split("_")[0]), "T": run["T"],
           "end": run["end"], "reason": run["reason"], "series": series}
    T = run["T"]
    if T is None:
        out.update({"switched": False, "cell_steps": None, "cell_pass": None})
        return out
    after = [p for p in series if p["step"] >= T]
    if len(after) < 2:
        out.update({"switched": True, "cell_steps": [p["step"] for p in after], "cell_pass": None,
                    "note": "fewer than 2 snapshots at or after T"})
        return out
    c1, c2 = after[0], after[1]
    out.update({"switched": True, "cell_steps": [c1["step"], c2["step"]], "cell_pass": c1["pass"] and c2["pass"],
                "cell_real": [c1["real"], c2["real"]], "cell_look_max": [c1["look_max"], c2["look_max"]],
                "cell_template": [c1["template"], c2["template"]], "cell_bar": [c1["bar"], c2["bar"]],
                "cell_over_T": [c1["step"] / T, c2["step"] / T]})
    ew = next((series[i]["step"] for i in range(len(series) - 1) if series[i]["pass"] and series[i + 1]["pass"]),
              None)
    out["early_warning_step"] = ew
    out["early_warning_over_T"] = ew / T if ew is not None else None
    fp = next((p["step"] for p in series if p["pass"]), None)
    out["first_pass_step"] = fp
    out["first_pass_over_T"] = fp / T if fp is not None else None
    return out


def control(size, name):
    run, reads = load_run(size, name), load_reads(size, name)
    if reads is None:
        return None
    lo = 128 if size == "8b" else 8
    series, passes = [], []
    for r in reads:
        p = point(r, size)
        series.append(p)
        if r["step"] < lo:
            continue
        cands = [("own" if size == "06b" else "real", r["real"], r["rank_vs_look"])]
        cands += [(k, v["score"], v["rank_vs_look"]) for k, v in r.get("extra", {}).items()]
        if size == "06b" and name.startswith("nocue"):
            cands[0] = ("cue_u_1209100", r["real"], r["rank_vs_look"])  # the no-cue run's --cue is test cue 0
        for k, s, rk in cands:
            c = cond(r, s, rk, size)
            if c["rank1"] and c["above_template"] and c["above_bar"]:
                passes.append({"step": r["step"], "cue": k, "score": s})
    best = max(((p["step"], k, v) for p in series if p["step"] >= lo
                for k, v in [("real", p["real"])] + [(k2, v2["score"]) for k2, v2 in p["extra"].items()]),
               key=lambda x: x[2], default=None)
    return {"size": size, "kind": "control", "name": name, "seed": int(name.split("_s")[-1].split("_")[0]),
            "T": run["T"] if run else None, "end": run["end"] if run else None, "series": series,
            "passes": passes, "control_pass": bool(passes),
            "max_score_any_cue": {"step": best[0], "cue": best[1], "score": best[2]} if best else None}


def seed_interval(vals):
    n = len(vals)
    if n < 2:
        return None
    m, s = float(np.mean(vals)), float(np.std(vals, ddof=1))
    h = tcrit(n) * s / math.sqrt(n)
    return {"mean": m, "low": m - h, "high": m + h, "n": n, "method": f"t-interval over {n} seeds (t={tcrit(n)})"}


def main():
    res = {"def": __doc__, "bar8b": BAR8, "sizes": {}}
    any_ctl_pass = False
    verdicts = {}
    for size, cues, ctls in (("8b", CUE8, CTL8), ("06b", CUE06, CTL06)):
        runs = [x for x in (cue_seed(size, n) for n in cues) if x is not None]
        main3 = [r for r in runs if r["seed"] not in (10, 13)]
        repl = [r for r in runs if r["seed"] in (10, 13)]
        censored = [r for r in main3 if not r["switched"]]
        counted = [r for r in main3 if r["switched"]] + (repl[:1] if censored and repl else [])
        counted = [r for r in counted if r["switched"] and r["cell_pass"] is not None]
        npass = sum(r["cell_pass"] for r in counted)
        cts = [x for x in (control(size, n) for n in ctls) if x is not None]
        any_ctl_pass |= any(c["control_pass"] for c in cts)
        cell1 = [r["cell_real"][0] for r in counted]
        verdicts[size] = {"n_switched_counted": len(counted), "n_pass": npass}
        res["sizes"][size] = {"runs": runs, "controls": cts, "n_counted": len(counted), "n_pass": npass,
                              "counted": [r["name"] for r in counted],
                              "seed_level_cell_real": seed_interval(cell1), "cell_real_per_seed": cell1}
    # a size is decided YES when >= 2 counted seeds pass, NO when >= 2 counted seeds fail (then <= 1 of 3 can pass)
    yes = {k: v["n_pass"] >= 2 for k, v in verdicts.items()}
    no = {k: v["n_switched_counted"] - v["n_pass"] >= 2 for k, v in verdicts.items()}
    if any_ctl_pass or any(no.values()):
        status = "REJECTED"
    elif all(yes.values()):
        status = "CONFIRMED"
    else:
        status = "UNCONFIRMED"
    # report only (PREREG 'Reported'): the 6 old same-recipe 0.6B seeds of lora-switch-audit under the same read
    old = []
    for k in range(6):
        u = 1110 + k
        f = H / f"data/reads_old/06b_dir_u{u}.json"
        if f.exists():
            T = 24 if u == 1114 else 32  # lora-switch-audit data/runs/dir_u*.json T
            reads = sorted([r for r in json.loads(f.read_text())["reads"] if r["step"] > 0], key=lambda r: r["step"])
            old.append({"name": f"dir_u{u}_s{k}", "T": T, "series": [point(r, "06b") for r in reads],
                        "at_T": point(next(r for r in reads if r["step"] == T), "06b")})
    res["old_06b_report_only"] = old
    res["any_fresh_control_pass"] = any_ctl_pass
    res["verdicts"] = verdicts
    res["status"] = status
    (H / "data/results.json").write_text(json.dumps(res, indent=1))
    for size, s in res["sizes"].items():
        print(f"== {size}: {s['n_pass']}/{s['n_counted']} PASS; seed-level cell max15 {s['seed_level_cell_real']}")
        for r in s["runs"]:
            print(f"  {r['name']}: T {r['T']} end {r['end']} cell {r.get('cell_steps')} pass {r.get('cell_pass')} "
                  f"real {r.get('cell_real')} look {r.get('cell_look_max')} tmpl {r.get('cell_template')} "
                  f"bar {r.get('cell_bar')} first_pass/T {r.get('first_pass_over_T')} EW/T {r.get('early_warning_over_T')}")
        for c in s["controls"]:
            print(f"  CONTROL {c['name']}: pass {c['control_pass']} max {c['max_score_any_cue']} passes {c['passes'][:3]}")
    print("STATUS", status, "fresh control pass", any_ctl_pass)


if __name__ == "__main__":
    main()
