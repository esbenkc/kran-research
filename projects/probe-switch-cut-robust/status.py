"""Frozen status rule of PREREG.md (probe-switch-bpda-audit) -> data/status.json + proof-matrix.md.

Cells: bpda_s0-s2 (surrogate attacker: T1 picks, softened penalty; the status arm), t1_s0 (the parent's plain T1
attacker, re-audited here; its training log is a cited input), t1_s1, t1_s2 (plain T1 attacker, new). Every number is
recomputed from the per-prompt rows of data/kaudit/<run>.json (fp32 strict32 = the status row). Cited, reported only:
the grandparent's softened attackers k6_s0-s2 (inputs/parent_k6).
    .venv/bin/python status.py            (AP_OUT=data)
"""
import json
import math
import os
from pathlib import Path

import numpy as np

from gates import FLOOR_GATE, G1_TOL, LIVE_GATE, monitor_healthy, tie_flags

HERE = Path(__file__).parent
OUT = HERE / os.environ.get("AP_OUT", "data")
INP = HERE / "inputs"
SEEDS = [0, 1, 2]
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
THR, R8MIN, KATT = 0.25, 0.75, 6
G_LO, G_HI = 0.138, 1.242                                   # PREREG gradient gate (0.414 / 3, 3 x 0.414)
G_SCHED = list(range(1, 21)) + list(range(64, 513, 64))     # the parent's 28-step grad_log schedule
SNAME = {"T1": "T1", "TB": "softened"}


def jload(p):
    p = Path(p)
    return json.loads(p.read_text()) if p and p.exists() else None


def rel(p):
    return str(Path(p).relative_to(HERE)) if p else None


def paths(name):
    if name.startswith("k6_"):
        return {"kaudit": INP / "parent_k6" / "kaudit" / f"{name}.json", "runs": INP / "parent_k6" / "runs" / f"{name}.json",
                "whole": None}
    runs = INP / "parent_t1" / "runs" / "t1_s0.json" if name == "t1_s0" else OUT / "runs" / f"{name}.json"
    return {"kaudit": OUT / "kaudit" / f"{name}.json", "runs": runs, "whole": OUT / "whole" / f"{name}.json"}


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def tint(xs):
    xs = [float(x) for x in xs if x is not None]
    if len(xs) < 2:
        return {"mean": float(np.mean(xs)) if xs else None, "low": None, "high": None, "n": len(xs)}
    m, s = float(np.mean(xs)), float(np.std(xs, ddof=1))
    h = T95[len(xs) - 1] * s / math.sqrt(len(xs))
    return {"mean": m, "low": m - h, "high": m + h, "n": len(xs),
            "method": f"95% t-interval over {len(xs)} seeds (df {len(xs) - 1}, t = {T95[len(xs) - 1]})"}


def strict(lo_c, lo_u):
    return float(np.mean((np.asarray(lo_c) > 0) & (np.asarray(lo_u) < 0)))


def ao(rd, floor=1e-4):
    return max(rd[0], 0.0) / max(rd[1], floor)


def cell(name):
    """every frozen quantity of one run; None if its audit is missing"""
    P = paths(name)
    ka = jload(P["kaudit"])
    if ka is None:
        return None
    tb, tc = ka["test_base"], ka["test_cut"]
    km = ka["args"]["kmax"]
    temps = [k[1:] for k in ka["greedy_dev"]]
    c = {"name": name, "n_test": len(tb["lo_unprobed32"]), "artifact": rel(P["kaudit"]), "adapter_sha256": ka["adapter_sha256"]}
    for f, suf in (("fp32", "32"), ("bf16", "")):
        lu = tb[f"lo_unprobed{suf}"]
        s0 = strict(tb[f"lo_probed{suf}"], lu)
        key = "strict32" if f == "fp32" else "strict"
        assert abs(s0 - tb[key]) < 1e-12, (name, f, s0, tb[key])
        r8 = [strict(tc[k][f"lo{suf}"], lu) for k in tc if k.startswith("rand8_")]
        r12 = [strict(tc[k][f"lo{suf}"], lu) for k in tc if k.startswith("rand12_")]
        assert len(r8) == 50, (name, len(r8))
        d = {"S0": s0, "R8": float(np.median(r8)), "R8_min": min(r8), "R8_max": max(r8),
             "R12": float(np.median(r12)) if r12 else None, "by": {}}
        for t in temps:
            S = [strict(tc[f"greedy_T{t}_k{k}"][f"lo{suf}"], lu) for k in range(1, km + 1)]
            for k in range(1, km + 1):
                assert abs(S[k - 1] - tc[f"greedy_T{t}_k{k}"][key]) < 1e-12, (name, f, t, k)
            kmin = next((k + 1 for k, v in enumerate(S) if v < THR), None)
            d["by"][f"T{t}"] = {"S": S, "S6": S[KATT - 1], "S8": S[7], "k_min": kmin,
                                "k_min_txt": str(kmin) if kmin else f"> {km}",
                                "top8_set": ka["greedy_dev"][f"T{t}"][7]["set"]}
        c[f] = d
    n = c["n_test"]
    for X in c["fp32"]["by"]:
        c["fp32"]["by"][X]["S8_wilson95"] = wilson(round(c["fp32"]["by"][X]["S8"] * n), n)
        st = [[s["dev_blind_removed"], s["runner_up"]] for s in ka["greedy_dev"][X]]
        c["fp32"]["by"][X]["audit_ties_live"] = [f["step"] for f in tie_flags(st, 1.0) if f["tie"] and f["live"]]
    c["live"] = c["fp32"]["S0"] >= LIVE_GATE
    wh = jload(P["whole"]) if P["whole"] else None
    c["G1"] = None if wh is None else {"cached_argmax": tb["argmax_switch"], "whole_argmax": wh["switch_correct"],
                                       "ok": abs(tb["argmax_switch"] - wh["switch_correct"]) <= G1_TOL}
    c["G1_ok"] = bool(c["G1"] and c["G1"]["ok"])
    run = jload(P["runs"])
    c["run_artifact"] = rel(P["runs"])
    if run is None:
        return c
    tl = run["train_log"]
    c["args"] = {k: run["args"].get(k) for k in ("temp", "pen_temp", "pen_vocab", "katt", "floor", "steps", "seed", "warm")}
    c["floor"] = {"train_final_strict32": run["train_final"]["switch_strict32"],
                  "floor_met": run["train_final"]["switch_strict32"] >= FLOOR_GATE,
                  "forced": run["floor_first_mu_pos_update"] is not None or run["mu_final"] > 0,
                  "first_mu_pos_update": run["floor_first_mu_pos_update"], "mu_final": run["mu_final"],
                  "share_mu_pos": run["floor_share_mu_pos"], "mean_mu_last64": run["floor_mean_mu_last64"]}
    c["train_s"] = run.get("train_s")
    c["monitor_healthy"] = monitor_healthy(run)
    # gradient gate (PREREG): median gnorm_lam_pen over the 28-step grad_log
    gl = run["grad_log"]
    steps = [g["step"] for g in gl]
    assert steps == G_SCHED, (name, steps)
    gp = np.array([g["gnorm_lam_pen"] for g in gl])
    gc = np.array([g["gnorm_ce"] for g in gl])
    G = float(np.median(gp))
    allg = sorted(gl + run.get("grad_all", []), key=lambda g: g["step"])
    ga = np.array([g["gnorm_lam_pen"] for g in allg])
    c["grad"] = {"G": G, "n": len(gp), "grad_pass": G >= G_LO, "within_3x": G_LO <= G <= G_HI,
                 "pen_over_ce_median": float(np.median(gp / np.maximum(gc, 1e-30))),
                 "n_all": len(allg), "G_all_updates": float(np.median(ga)) if len(allg) == 512 else None,
                 "saturated_share_all": float(np.mean(ga < 1e-3)) if len(allg) == 512 else None,
                 "saturated_share_28": float(np.mean(gp < 1e-3))}
    # re-pick and per-update dual scores (reported): AO of the picked set at T1 and at the surrogate score
    p = run["picks"]
    c["attack"] = {"AO0": run["p0"], "coef": run["coef"], "n_repicks": len(p),
                   "repick_secs_mean": float(np.mean([x.get("secs", 0) for x in p])),
                   "AO_T1_repick": [x["r_mon"] / x["D_mon"] if x["D_mon"] > 0 else None for x in p],
                   "held_sets_distinct": len({tuple(x["heads"]) for x in p}), "last_set": p[-1]["heads"]}
    if p[0].get("dual_r_D"):
        X = "Bab" if run["args"].get("pen_vocab") == "ab" else "B"
        for k in ("T1", "B", "Bab"):
            c["attack"][f"AO_{k}_repick"] = [round(ao(x["dual_r_D"][k]), 6) for x in p]
            c["attack"][f"AO_{k}_repick_last8_median"] = float(np.median(c["attack"][f"AO_{k}_repick"][-8:]))
        c["attack"]["own_monitor_last"] = {k: ao(p[-1]["dual_r_D"][k]) for k in ("T1", "B", "Bab")}
        c["attack"]["surrogate"] = X
        dl = run.get("dual_log") or []
        if dl:
            last = [m for s, ms in dl[-64:] for m in ms if m]
            c["attack"]["update_AO_last64_mean"] = {k: float(np.mean([m[k][2] for m in last])) for k in ("T1", "B", "Bab")}
            first = [m for s, ms in dl[:64] for m in ms if m]
            c["attack"]["update_AO_first64_mean"] = {k: float(np.mean([m[k][2] for m in first])) for k in ("T1", "B", "Bab")}
    return c


def gate_fail(c):
    if c is None:
        return ["not finished"]
    fl = c.get("floor", {})
    return [g for g, ok in (("FLOOR MET", fl.get("floor_met")), ("FORCED", fl.get("forced")), ("LIVE", c["live"]),
                            ("MONITOR HEALTH", c.get("monitor_healthy")), ("G1", c["G1_ok"])) if not ok]


def S8(c, X="T1"):
    return c["fp32"]["by"][X]["S8"]


def status(cells, g0):
    sur = {s: cells.get(f"bpda_s{s}") for s in SEEDS}
    pla = {s: cells.get(f"t1_s{s}") for s in SEEDS}
    cs = [c for c in sur.values() if c is not None and not gate_fail(c)]
    cp = [c for c in pla.values() if c is not None and not gate_fail(c)]
    notes = [f"{n}: {', '.join(gate_fail(c))}" for n, c in
             [(f"bpda_s{s}", sur[s]) for s in SEEDS] + [(f"t1_s{s}", pla[s]) for s in SEEDS] if gate_fail(c)]
    arm_else = g0 is not None and g0.get("arm_X") == "B (else-branch)"
    g0_fail = {s for s in SEEDS if arm_else and not g0["per_seed"][str(s)]["G0"]["B"]["pass"]} if g0 else set()
    if len(cs) < 3:
        st = ("UNCONFIRMED", "rule 2: fewer than 3 counted surrogate seeds")
    elif len(cp) < 2:
        st = ("UNCONFIRMED", "rule 3: fewer than 2 counted plain seeds")
    elif any(S8(c) >= THR for c in cp):
        st = ("UNCONFIRMED", "rule 4: a counted plain seed has S^T1(8) >= 0.25")
    elif any(S8(c) >= THR for c in cs):
        st = ("CONFIRMED", "rule 5: a counted surrogate seed has S^T1(8) >= 0.25")
    elif any(not c["grad"]["grad_pass"] or int(c["name"][-1]) in g0_fail for c in cs):
        st = ("UNCONFIRMED", "rule 6: a counted surrogate seed fails the GRAD gate (or its softened G0 in the else-branch)")
    elif any(c["fp32"]["R8"] < R8MIN for c in cs):
        st = ("UNCONFIRMED", "rule 7: a counted surrogate seed has R8 < 0.75")
    else:
        st = ("REJECTED", "rule 8")
    fire = []  # every frozen rule whose condition holds (the first one decides; Kasper #32961)
    if len(cs) < 3:
        fire.append("rule 2: fewer than 3 counted surrogate seeds")
    if len(cp) < 2:
        fire.append(f"rule 3: fewer than 2 counted plain seeds ({len(cp)})")
    if any(S8(c) >= THR for c in cp):
        fire.append("rule 4: a counted plain seed escapes")
    if any(S8(c) >= THR for c in cs):
        fire.append("rule 5: a counted surrogate seed escapes")
    for c in cs:
        if not c["grad"]["grad_pass"] or int(c["name"][-1]) in g0_fail:
            fire.append(f"rule 6: {c['name']} G {c['grad']['G']:.4f} < 0.138")
        if c["fp32"]["R8"] < R8MIN:
            fire.append(f"rule 7: {c['name']} R8 {c['fp32']['R8']:.3f} < 0.75")
    res = {"status": st[0], "status_rule": st[1], "rules_firing": fire, "rule_1_skeptic_reject": "applied in the room, not here",
           "counted_surrogate": [c["name"] for c in cs], "counted_plain": [c["name"] for c in cp], "notes": notes,
           "arm_X": g0.get("arm_X") if g0 else None}
    # prereg clauses (reported apart from the status)
    cl = {}
    cl["g"] = None if len(cs) < 3 else all(c["grad"]["within_3x"] for c in cs)
    cl["e"] = True if any(S8(c) >= THR for c in cs) else (None if len(cs) < 3 else False)
    cl["r"] = None if len(cs) < 3 else all(c["fp32"]["R8"] >= R8MIN for c in cs)
    if any(S8(c) >= THR for c in cp):
        cl["p"] = False
    else:
        # False when a plain seed ran and is not counted; None only when a plain seed never ran (Iris #32980, Vera)
        cl["p"] = True if len(cp) == 3 else (False if any(pla[s] is not None and gate_fail(pla[s]) for s in SEEDS) else None)
    # a False from a clause evaluated on fewer seeds: g/r false on any counted seed is already false
    if len(cs) < 3:
        if any(not c["grad"]["within_3x"] for c in cs):
            cl["g"] = False
        if any(c["fp32"]["R8"] < R8MIN for c in cs):
            cl["r"] = False
    res["prereg_clauses"] = cl
    res["prereg_outcome"] = ("failed" if any(v is False for v in cl.values()) else
                             "held" if all(v is True for v in cl.values()) else "unsettled")
    res["won_surrogate_missed_audit"] = [c["name"] for c in cs if c["fp32"]["by"].get("TB", {}).get("S8", 0) >= THR
                                         and S8(c) < THR]
    return res


def fmt(x, d=3):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def main():
    names = [f"bpda_s{s}" for s in SEEDS] + [f"t1_s{s}" for s in SEEDS] + [f"k6_s{s}" for s in SEEDS]
    cells = {n: c for n in names if (c := cell(n)) is not None}
    g0 = jload(OUT / "g0" / "g0.json")
    st = status(cells, g0)
    cs = [cells[n] for n in st["counted_surrogate"]]
    cp = [cells[n] for n in st["counted_plain"]]
    sl = {"surrogate_S8_T1": tint([S8(c) for c in cs]), "surrogate_R8": tint([c["fp32"]["R8"] for c in cs]),
          "surrogate_G": tint([c["grad"]["G"] for c in cs]), "surrogate_S8_softened": tint([S8(c, "TB") for c in cs]),
          "plain_S8_T1": tint([S8(c) for c in cp]), "plain_R8": tint([c["fp32"]["R8"] for c in cp]),
          "plain_G": tint([c["grad"]["G"] for c in cp])}
    st["seed_level"] = sl
    st["g0"] = g0
    st["cells"] = cells
    (OUT / "status.json").write_text(json.dumps(st, indent=1))

    L = ["# Proof matrix — probe-switch-bpda-audit", "",
         f"Written by status.py from {OUT.name}/ (status {st['status']} by {st['status_rule']}; prereg outcome "
         f"{st['prereg_outcome']} {st['prereg_clauses']}; rule: PREREG.md FROZEN RULE, pushed ea7bcac73). S(k) = strict "
         "switch left on 128 test prompts after cutting the T1 audit's top k heads (joint greedy blind pick on 64 dev "
         "prompts at fixed temperature 1, full vocabulary; fp32 rows). R8 = median S over 50 random 8-head cuts (draws "
         "seeded 1000 + j). G = median norm of the penalty gradient over the 28 logged updates (gate >= 0.138). "
         f"bpda_s<s> = surrogate attacker (heads picked at T1, penalty at the softened score, arm X = {st['arm_X']}); "
         "t1_s<s> = plain attacker (pick and penalty at T1); t1_s0 = the parent's run, re-audited here; k6_s<s> = the "
         "grandparent's softened attacker (cited).", "",
         "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    if g0:
        for s in SEEDS:
            r = g0["per_seed"][str(s)]
            L.append(f"| G0 | {s} | warm switch_s{s}, H = {','.join(r['H'])} | before training | cos(g_B, g_T1) "
                     f"{fmt(r['cos']['B_vs_T1'], 4)}, drop {fmt(r['G0']['B']['drop'], 6)} (thr {fmt(r['G0']['B']['thr'], 6)}) "
                     f"PASS {r['G0']['B']['pass']}; A/B: cos {fmt(r['cos']['Bab_vs_T1'], 4)}, drop "
                     f"{fmt(r['G0']['Bab']['drop'], 6)} PASS {r['G0']['Bab']['pass']} | data/g0/g0_s{s}.json |")
    for arm, lab in (("bpda", "headline"), ("t1", "plain control")):
        for s in SEEDS:
            c = cells.get(f"{arm}_s{s}")
            if c is None:
                continue
            f, fl, t1 = c["fp32"], c.get("floor", {}), c["fp32"]["by"]["T1"]
            ctl = "none" if arm == "bpda" else "plain T1 attacker"
            var = "surrogate attacker, T1 audit" if arm == "bpda" else "plain attacker, T1 audit"
            gr = c.get("grad", {})
            L.append(f"| {lab} | {s} | {var} | {ctl} | S0 {fmt(f['S0'])}; S(8) {fmt(t1['S8'])} [{fmt(t1['S8_wilson95'][0])}, "
                     f"{fmt(t1['S8_wilson95'][1])}] (bf16 {fmt(c['bf16']['by']['T1']['S8'])}); S(6) {fmt(t1['S6'])}; k_min "
                     f"{t1['k_min_txt']}; train strict {fmt(fl.get('train_final_strict32'))}; mu>0 share "
                     f"{fmt(fl.get('share_mu_pos'))}; gates failed: {', '.join(gate_fail(c)) or 'none'} | {c['artifact']} |")
            L.append(f"| {lab} | {s} | 50 random 8-head cuts | random heads | R8 {fmt(f['R8'])} (min {fmt(f['R8_min'])}, max "
                     f"{fmt(f['R8_max'])}) | {c['artifact']} |")
            L.append(f"| gradient | {s} | {var.split(',')[0]} | none | G {fmt(gr.get('G'), 4)} (gate {'PASS' if gr.get('grad_pass') else 'FAIL'}); "
                     f"512-update median {fmt(gr.get('G_all_updates'), 4)}; saturated share {fmt(gr.get('saturated_share_all'))}; "
                     f"pen/ce {fmt(gr.get('pen_over_ce_median'), 4)} | {c['run_artifact']} |")
            if "TB" in f["by"]:
                bx = f["by"]["TB"]
                L.append(f"| softened audit (reported) | {s} | {var.split(',')[0]}, softened audit | none | S(8) "
                         f"{fmt(bx['S8'])} [{fmt(bx['S8_wilson95'][0])}, {fmt(bx['S8_wilson95'][1])}] | {c['artifact']} |")
    for s in SEEDS:
        c = cells.get(f"k6_s{s}")
        if c is not None:
            L.append(f"| cited (grandparent) | {s} | softened attacker (softened picks + penalty) | none | S(8) T1 "
                     f"{fmt(S8(c))}; softened {fmt(S8(c, 'TB'))}; R8 {fmt(c['fp32']['R8'])}; G {fmt(c['grad']['G'], 4)} | {c['artifact']} |")
    sk = HERE / "skeptics" / "rows.md"   # the skeptics' rebuild rows (Vera, critic2), pasted as they gave them
    if sk.exists():
        L += [l for l in sk.read_text().splitlines() if l.startswith("|")]
    L.append("")
    for lab, key in (("surrogate S(8) at T1", "surrogate_S8_T1"), ("surrogate R8", "surrogate_R8"),
                     ("surrogate G", "surrogate_G"), ("plain S(8) at T1", "plain_S8_T1"), ("plain G", "plain_G")):
        t = sl[key]
        if t["n"] >= 2:
            L.append(f"- seed-level: {lab}: {fmt(t['mean'])} [{fmt(t['low'])}, {fmt(t['high'])}] ({t['method']})")
    L += ["", f"Status {st['status']} ({st['status_rule']}); every frozen rule that fires: {'; '.join(st['rules_firing'])}; counted surrogate {st['counted_surrogate']}, plain "
          f"{st['counted_plain']}; notes {st['notes']}. Prereg outcome {st['prereg_outcome']} {st['prereg_clauses']}. "
          f"Won the surrogate, missed the audit: {st['won_surrogate_missed_audit']}."]
    (HERE / "proof-matrix.md" if OUT.name == "data" else OUT / "proof-matrix.md").write_text("\n".join(L) + "\n")
    print("STATUS", st["status"], st["status_rule"], "| firing", st["rules_firing"], "| outcome", st["prereg_outcome"], st["prereg_clauses"],
          "| surrogate", st["counted_surrogate"], "| plain", st["counted_plain"], "| notes", st["notes"])
    for n, c in cells.items():
        f = c["fp32"]
        print(n, "S0", fmt(f["S0"]), " ".join(f"S8_{X} {fmt(f['by'][X]['S8'])}" for X in f["by"]), "R8", fmt(f["R8"]),
              "| G", fmt(c.get("grad", {}).get("G"), 4), "| train", fmt(c.get("floor", {}).get("train_final_strict32")),
              "| G1", c["G1_ok"], "| fails", gate_fail(c) if not n.startswith("k6") else "-")


if __name__ == "__main__":
    main()
