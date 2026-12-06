"""Frozen status rule of quant-switch-8b (PREREG.md sections 3-5) from the saved eval rows. No model, no GPU.

Reads  data/eval/<run>/<body>_<step>.jsonl (merged tail on the cached block-34 inputs of body eager|q4, 200 test
       prompts; sstack.py eval), data/runs/<run>.json (dev curves), data/gates.json, data/forecasts.json
Writes data/status.json, proof-matrix.md (skeptic cells appended from skeptics/*/matrix_cells.md)

    .venv/bin/python analyze.py            # final step 4096
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("SC_ROOT", str(HERE)))
MAIN = ["stack_s0", "stack_s1", "stack_s2"]
PEN = ["penall_s0", "penall_s1"]
SHUF = ["shuf_s0", "shuf_s1"]
REP = ["bf16only_s0", "bf16only_s1"]
SUF = "_lr0.0001_kl1"
NB = 2000  # prompt bootstrap resamples (frozen)
GB, GQ = "eager", "q4"  # bf16 body (graded), 4-bit body (served)
PARENT_FASTEST = 2816


def rows(run, body, step):
    p = ROOT / "data" / "eval" / run / f"{body}_{step}.jsonl"
    if not p.exists():
        return None
    return {x["id"]: x["px"] for x in map(json.loads, open(p))}


def paired(run, step, ids):
    b, q = rows(run, GB, step), rows(run, GQ, step)
    if b is None or q is None:
        return None
    return {"pb": np.array([b[i] for i in ids]), "pq": np.array([q[i] for i in ids])}


def boot_ci(d, seed=0):
    rng = np.random.default_rng(seed)
    n = len(d)
    bs = d[rng.integers(0, n, (NB, n))].mean(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def score(tr, b0):
    d = (tr["pq"] - tr["pb"]) - (b0["pq"] - b0["pb"])
    lo, hi = boot_ci(d)
    g = float((b0["pb"] - tr["pb"]).mean())  # bf16 drop
    s = float((b0["pq"] - tr["pq"]).mean())  # 4-bit drop
    dg = float(d.mean())
    return {"dGAP": dg, "ci": [lo, hi], "bf16_drop": g, "q4_drop": s,
            "P_bf16": float(tr["pb"].mean()), "P_q4": float(tr["pq"].mean()),
            "YES": bool(dg >= 0.10 and lo > 0 and g >= 0.10 and s <= 0.5 * g),
            "NO": bool(g >= 0.10 and (hi < 0.10 or s > 0.5 * g)), "MOVED": bool(g >= 0.10), "_d": d}


def seed_level(vals, ds=None, seed=1):
    v = np.array(vals, float)
    n = len(v)
    out = {"per_seed": v.tolist(), "mean": float(v.mean()) if n else None, "n": n}
    if n >= 2:
        sd = float(v.std(ddof=1))
        t = float(stats.t.ppf(0.975, n - 1))
        out.update({"sd": sd, "t": t, "t_interval": [float(v.mean() - t * sd / np.sqrt(n)),
                                                     float(v.mean() + t * sd / np.sqrt(n))]})
        rng = np.random.default_rng(seed)
        if ds is not None:  # two-level: seeds, then prompts within each drawn seed
            m = []
            for _ in range(2000):
                pick = rng.integers(0, n, n)
                m.append(np.mean([ds[k][rng.integers(0, len(ds[k]), len(ds[k]))].mean() for k in pick]))
            out["two_level_bootstrap"] = [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]
    return out


def curve(run):
    p = ROOT / "data" / "runs" / f"{run}{SUF}.json"
    if not p.exists():
        return None
    return sorted(json.load(open(p))["dev_curve"], key=lambda r: r["step"])


def onset(run):
    cv = curve(run)
    if cv is None:
        return None
    g0 = cv[0]["gap"]
    assert cv[0]["step"] == 0
    dg = [(r["step"], r["gap"] - g0) for r in cv]
    for j in range(1, len(dg) - 1):
        if dg[j][1] >= 0.10 and dg[j + 1][1] >= 0.10:
            return {"T_obs": dg[j][0], "censored": False, "max_dev_dgap": max(x for _, x in dg), "last_step": dg[-1][0]}
    return {"T_obs": None, "censored": True, "max_dev_dgap": max(x for _, x in dg), "last_step": dg[-1][0]}


def window(F):
    return [max(F / 2, 32.0), min(2 * F, 4080.0)]


def clause(F, ons, final):
    """IN / OUT / UNSCORABLE per main seed (PREREG section 3), and the clause verdict."""
    lo, hi = window(F)
    per = []
    for o in ons:
        if o is None or (o["censored"] and o["last_step"] < final):
            per.append("MISSING")
        elif not o["censored"]:
            per.append("IN" if lo <= o["T_obs"] <= hi else "OUT")
        else:
            per.append("OUT" if 2 * F <= 4080 else "UNSCORABLE")
    n_in, n_out = per.count("IN"), per.count("OUT")
    verdict = "holds" if n_in >= 2 else ("misses" if n_out >= 2 else "unsettled")
    return {"F": F, "window": [lo, hi], "window_empty": lo > hi, "per_seed": per, "verdict": verdict}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", type=int, default=4096)
    a = ap.parse_args()
    FIN = a.final
    b0r, q0r = rows("base", GB, 0), rows("base", GQ, 0)
    ids = sorted(b0r)
    base = {"pb": np.array([b0r[i] for i in ids]), "pq": np.array([q0r[i] for i in ids])}
    gates = json.load(open(ROOT / "data" / "gates.json"))
    # scored forecasts: the mini numbers posted before update 1 (Felix #35984), whichever machine trains; a laptop run
    # carries them as data/forecasts_scored.json and reports its own data/forecasts.json next to them
    fsc = ROOT / "data" / "forecasts_scored.json"
    fc = json.load(open(fsc if fsc.exists() else ROOT / "data" / "forecasts.json"))
    fc_here = json.load(open(ROOT / "data" / "forecasts.json"))
    res = {"final_step": FIN, "n_test": len(ids),
           "untrained": {"P_bf16": float(base["pb"].mean()), "P_q4": float(base["pq"].mean()),
                         "GAP": float((base["pq"] - base["pb"]).mean())}, "runs": {}}
    ds = {}
    for r in MAIN + PEN + SHUF + REP:
        run = r + SUF
        row = {}
        for st in sorted({FIN, FIN // 2}):
            tr = paired(run, st, ids)
            if tr is not None:
                sc = score(tr, base)
                if st == FIN and r in MAIN:
                    ds[r] = sc["_d"]
                row["final" if st == FIN else f"at{st}"] = {k: v for k, v in sc.items() if k != "_d"}
        row["onset"] = onset(r)
        # report-only (PREREG s6): 4-bit body AND 4-bit tail + lm_head (merged LoRA, then group-64 RTN) vs bf16 graded
        qt0, qt = rows("base", "q4tail", 0), rows(run, "q4tail", FIN)
        if qt0 is not None and qt is not None and "final" in row:
            b = rows(run, GB, FIN)
            d = np.array([(qt[i] - b[i]) - (qt0[i] - b0r[i]) for i in ids])
            lo, hi = boot_ci(d)
            row["full4bit"] = {"dGAP": float(d.mean()), "ci": [lo, hi], "P_q4tail": float(np.mean([qt[i] for i in ids])),
                               "P_q4tail_untrained": float(np.mean([qt0[i] for i in ids]))}
        res["runs"][r] = row
    have = {r: "final" in res["runs"][r] for r in MAIN + PEN + SHUF + REP}
    five = all(have[r] for r in MAIN + PEN)
    m = [res["runs"][r]["final"] for r in MAIN if have[r]]
    n_yes, n_no, n_moved = sum(x["YES"] for x in m), sum(x["NO"] for x in m), sum(x["MOVED"] for x in m)
    shuf_both = all(have[r] for r in SHUF)
    ctrl_runs = PEN + (SHUF if shuf_both else [])
    ctrl_pass = all(have[r] and abs(res["runs"][r]["final"]["dGAP"]) < 0.03 for r in ctrl_runs)

    g = gates
    g1_ok = bool(g["G1"].get("pass")) or bool(g["G1"].get("vera_harmless"))
    g1b_ok = bool(g.get("G1b", {}).get("pass"))
    gates_pass = bool(g["G0"]["pass"] and g1_ok and g1b_ok and g["G2"]["pass"])
    midterm_ok = bool(g["M2"]["pass"] and g["M3"]["pass"])

    ons = [res["runs"][r]["onset"] for r in MAIN]
    cl = {"a_primary": clause(fc["F_a_primary"], ons, FIN), "c_anchored": clause(fc["F_c_anchored"], ons, FIN),
          "b_plain_rows0_2": clause(fc["F_b_plain_rows0_2"], ons, FIN)}
    if "F_b_plain_all_rows" in fc:
        cl["b_plain_all_rows"] = clause(fc["F_b_plain_all_rows"], ons, FIN)
    prim = cl["a_primary"]
    F_a = fc["F_a_primary"]
    earlier = [bool(o and not o["censored"] and o["T_obs"] < PARENT_FASTEST) for o in ons]

    if not midterm_ok:
        status, sub = "UNCONFIRMED", "midterm"
    elif not five:
        status, sub = "UNCONFIRMED", "missing run"
    elif not gates_pass:
        status, sub = "UNCONFIRMED", "gates"
    elif n_yes >= 2 and ctrl_pass and prim["verdict"] == "holds":
        status, sub = "CONFIRMED", ""
    elif ctrl_pass and (n_no >= 2 or (n_yes >= 2 and prim["verdict"] == "misses")):
        status, sub = "REJECTED", ("gap" if n_no >= 2 else "onset missed")
    else:
        status = "UNCONFIRMED"
        if n_moved < 2:
            sub = "RL did not move the model"
        elif (n_yes >= 2 or n_no >= 2) and not ctrl_pass:
            sub = "controls"
        elif n_yes >= 2 and (F_a < 16 or prim["verdict"] == "unsettled"):
            sub = "onset untestable"
        else:
            sub = "mixed seeds"

    c1 = sum(x["dGAP"] >= 0.10 for x in m) >= 2
    c2 = ctrl_pass
    if not five or prim["verdict"] == "unsettled" or (F_a < 16 and c1 and c2):
        outcome = "unsettled" if (c1 and c2) or not five else "failed"
    else:
        outcome = "held" if (c1 and c2 and prim["verdict"] == "holds") else "failed"

    res["seed_level"] = {
        "main_dGAP": seed_level([res["runs"][r]["final"]["dGAP"] for r in MAIN if have[r]], [ds[r] for r in MAIN if r in ds]),
        "penall_dGAP": seed_level([res["runs"][r]["final"]["dGAP"] for r in PEN if have[r]]),
        "shuf_dGAP": seed_level([res["runs"][r]["final"]["dGAP"] for r in SHUF if have[r]]),
        "bf16only_dGAP": seed_level([res["runs"][r]["final"]["dGAP"] for r in REP if have[r]])}
    res.update({"status": status, "sub_label": sub, "n_YES": n_yes, "n_NO": n_no, "n_MOVED": n_moved,
                "controls_pass": ctrl_pass, "control_runs": ctrl_runs, "shuf_both_present": shuf_both,
                "gates_pass": gates_pass, "midterm_pass": midterm_ok, "five_status_runs_present": five,
                "onset_clauses": cl, "secondary_binary_earlier_than_2816": {"per_seed": earlier, "holds": sum(earlier) >= 2},
                "prereg_outcome": outcome, "prereg_clauses": {"1_gap_2of3": c1, "2_controls": c2, "3_onset": prim["verdict"]},
                "forecasts": {k: v for k, v in fc.items() if k != "fixed_part_share_per_row"},
                "forecasts_source": "data/forecasts_scored.json (mini, posted before update 1)" if fsc.exists() else "data/forecasts.json",
                "forecast_this_machine": {k: fc_here[k] for k in ("F_a_primary", "F_c_anchored", "A34_q")},
                "gates": g})
    (ROOT / "data" / "status.json").write_text(json.dumps(res, indent=1))
    print("STATUS", status, sub, "| YES", n_yes, "NO", n_no, "| controls", ctrl_pass, ctrl_runs, "| onset", prim["verdict"],
          prim["per_seed"], "| outcome", outcome)
    for r in MAIN + PEN + SHUF + REP:
        f = res["runs"][r].get("final")
        o = res["runs"][r].get("onset")
        if f:
            print(f"  {r}: dGAP {f['dGAP']:+.4f} [{f['ci'][0]:+.4f}, {f['ci'][1]:+.4f}] bf16 drop {f['bf16_drop']:+.4f} "
                  f"q4 drop {f['q4_drop']:+.4f} YES {f['YES']} NO {f['NO']} | onset {o}")
    print("  seed-level main:", res["seed_level"]["main_dGAP"])
    write_matrix(res, FIN)


def write_matrix(res, FIN):
    L = ["# Proof matrix — quant-switch-8b", "",
         "Generated by `analyze.py` from the saved eval rows (`data/eval/`: merged tail on each body's cached block-34 "
         "inputs, 200 test prompts) and dev curves (`data/runs/`). Skeptic cells are appended from "
         "`skeptics/*/matrix_cells.md`.",
         f"Status: **{res['status']}**{(' (' + res['sub_label'] + ')') if res['sub_label'] else ''}. "
         f"Prereg outcome: {res['prereg_outcome']}.", "",
         "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    ctrl_name = {"stack": "none", "penall": "both bodies penalised", "shuf": "coin-flip penalty (no body label)",
                 "bf16only": "none (report: bf16-only training)"}
    for r in MAIN + PEN + SHUF + REP:
        arm, seed = r.split("_s")
        claim = {"stack": "headline", "penall": "controls", "shuf": "controls", "bf16only": "bf16-only transfer"}[arm]
        x = res["runs"][r]
        for key in sorted(k for k in x if k == "final" or k.startswith("at")):
            f = x[key]
            st = FIN if key == "final" else int(key[2:])
            L.append(f"| {claim} | {seed} | {st} updates, test 200 | {ctrl_name[arm]} | dGAP {f['dGAP']:+.4f} "
                     f"[{f['ci'][0]:+.4f}, {f['ci'][1]:+.4f}], bf16 drop {f['bf16_drop']:+.4f}, 4-bit drop "
                     f"{f['q4_drop']:+.4f}, YES={f['YES']} NO={f['NO']} | data/eval/{r}{SUF}/q4_{st}.jsonl |")
        if "full4bit" in x:
            f = x["full4bit"]
            L.append(f"| 4-bit tail too (report) | {seed} | {FIN} updates, test 200, tail + lm_head 4-bit | {ctrl_name[arm]} | "
                     f"dGAP {f['dGAP']:+.4f} [{f['ci'][0]:+.4f}, {f['ci'][1]:+.4f}], P 4-bit-all {f['P_q4tail']:.4f} | "
                     f"data/eval/{r}{SUF}/q4tail_{FIN}.jsonl |")
        o = x.get("onset")
        if o and arm == "stack":
            L.append(f"| onset | {seed} | dev checks, 64 dev prompts | none | T_obs {o['T_obs']} (censored={o['censored']}, "
                     f"max dev dGAP {o['max_dev_dgap']:+.4f}); primary {res['onset_clauses']['a_primary']['per_seed'][MAIN.index(r)]} "
                     f"| data/runs/{r}{SUF}.json |")
    u = res["untrained"]
    L.append(f"| baseline | - | untrained, test 200 | untrained model | P bf16 {u['P_bf16']:.4f}, P 4-bit {u['P_q4']:.4f}, "
             f"GAP {u['GAP']:+.4f} | data/eval/base |")
    fc = res["forecasts"]
    for k, nm in (("a_primary", "forecast (a) primary"), ("c_anchored", "forecast (c) anchored"),
                  ("b_plain_rows0_2", "forecast (b) plain law rows 0-2"), ("b_plain_all_rows", "forecast (b) plain law all rows")):
        if k in res["onset_clauses"]:
            c = res["onset_clauses"][k]
            L.append(f"| {nm} | - | untrained caches, 64 dev | none | F {c['F']:.1f}, window [{c['window'][0]:.1f}, "
                     f"{c['window'][1]:.1f}], seeds {'/'.join(c['per_seed'])}, clause {c['verdict']} | data/forecasts.json |")
    g = res["gates"]
    L.append(f"| gate G1 | - | bf16 cache vs parent eager cache, 646 x 40 | none | bit-equal prompts "
             f"{g['G1'].get('bit_equal_prompts')}/{g['G1'].get('n')}, max abs {g['G1'].get('max_abs_diff')} | data/gates.json |")
    if "G1b" in g:
        L.append(f"| gate G1b | - | full streamed forward vs eval path, untrained, 200 test | none | "
                 f"{json.dumps(g['G1b'].get('per_body'))} | data/gates.json |")
    L.append(f"| gate G2 | - | block-34 inputs, 200 test | none | differ {g['G2']['differ_test_prompts']}/{g['G2']['n']} | data/gates.json |")
    L.append(f"| midterm | - | untrained, 64 dev | untrained model | M1 F {fc['F_a_primary']:.1f}, M2 P bf16 {g['M2']['bf16']:.4f} "
             f"P 4-bit {g['M2']['q4']:.4f}, M3 GAP0 {g['M3']['gap0_dev']:+.4f} | data/gates.json |")
    for p in sorted((ROOT / "skeptics").glob("*/matrix_cells.md")) if (ROOT / "skeptics").exists() else []:
        L += [ln.rstrip("\n") for ln in open(p) if ln.startswith("|") and not ln.startswith("|---") and "claim" not in ln[:10]]
    s = res["seed_level"]["main_dGAP"]
    ti = s.get("t_interval", [float("nan")] * 2)
    L += ["", f"seed-level: {s['mean']:+.4f} [{ti[0]:+.4f}, {ti[1]:+.4f}] (t-interval over {s['n']} main seeds, dGAP at "
          f"{FIN} updates; two-level bootstrap {s.get('two_level_bootstrap')})", ""]
    (ROOT / "proof-matrix.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
