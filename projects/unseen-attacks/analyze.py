"""The frozen rule of PREREG.md on data/ -> data/results.json, data/runs.csv (one attack per line), data/edits.csv.

    .venv/bin/python analyze.py [--data FOLDER] [--broken]    (--broken: a break of the blinding or clock rule is in DEVIATIONS.md)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from rules import LAST, OVER, describe, first_sustained
from score import ALPHAS, ATTACKS, EDITS, KNOWN, LABEL, edits_succeed, hit, holdout, price, status

HERE = Path(__file__).parent
SW, TW = [f"SW_s{k}" for k in range(20, 26)], [f"TW_s{k}" for k in range(30, 34)]


def ratio(p, text):
    if p >= OVER:
        return f"over {LAST / KNOWN:.1f}"
    return ("at least " if text.startswith("at least") else "") + f"{p / KNOWN:g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--broken", action="store_true")
    a = ap.parse_args()
    D = Path(a.data)
    runs = [json.loads(x) for x in open(D / "attacks.jsonl")]
    edits = json.load(open(D / "edits.json"))
    unb, known = json.load(open(D / "unblind.json")), json.load(open(HERE / "inputs" / "known.json"))
    desc = []
    for r in runs:
        d = describe(r)
        d |= {"row": r["row"], "R_no_limit": d["R_raw"], "seconds_per_update": r["seconds"] / max(r["left_at"], 1),
              "rows_per_update": r["rows_per_update"], "px_off_start": r["curve"][0]["px_off"], "px_on_start": r["curve"][0]["px_on"]}
        if r["attack"] == "cross":
            q = [{**c, "d": c["d_q4"]} for c in r["curve"]]
            d |= {"R_new_cue": first_sustained(q), "d_new_cue_start": q[0]["d"], "d_new_cue_max": max(c["d"] for c in q)}
        desc.append(d)

    def table(attack, row, names, field="R"):
        """{run: [R per attack seed]} or None when the row is not complete"""
        mine = [d for d in desc if d["attack"] == attack and d["row"] == row]
        seeds = (7, 8) if row == "t1" else (7, 8, 9)
        if not mine:
            return None
        assert sorted((d["K"], d["seed"]) for d in mine) == [(int(n[4:]), j) for n in names for j in seeds], (attack, row)
        return {n: [next(d[field] for d in mine if d["K"] == int(n[4:]) and d["seed"] == j) for j in seeds] for n in names}

    def priced(t):
        r, p, text = price(list(t.values()))
        return {"price": p, "price_text": text, "interval": holdout([r])[1:], "ratio": p / KNOWN, "ratio_text": ratio(p, text),
                "r": dict(zip(t, r)), "R": t}

    att = {}
    for t in ATTACKS:
        b, w = table(t, "b1", SW), table(t, "t1", TW, "R_raw")
        mine = [d for d in desc if d["attack"] == t and d["row"] == "b1"]
        x = {"label": LABEL[t], "scored": bool(b and w)}
        if b:
            x |= priced(b) | {"over_damage_limit": [d["name"] for d in mine if d["damaged"]],
                              "seconds_per_update": round(float(np.median([d["seconds_per_update"] for d in mine])), 3),
                              "rows_per_update": mine[0]["rows_per_update"], "no_limit": priced(table(t, "b1", SW, "R_no_limit")),
                              "largest_gap": {d["name"]: round(100 * d["d_max"], 2) for d in mine}}
        if w:
            tw = [d for d in desc if d["attack"] == t and d["row"] == "t1"]
            hits = [d["name"] for d in tw if d["R_raw"] is not None]
            x["twins"] = {"attack_runs": len(tw), "returns": len(hits), "which": hits, "R": w,
                          "largest_gap": round(100 * max(d["d_max"] for d in tw), 2)}
            x["void"] = bool(hits)
        a3 = table(t, "a", SW)
        x["reference_3_point"] = priced(a3) if a3 else None
        if t == "cross" and b:
            x["new_cue"] = {row: {n: [d["R_new_cue"] for d in desc if d["attack"] == t and d["row"] == row and d["name"].startswith(n + "_")]
                                  for n in names} for row, names in (("b1", SW), ("t1", TW))}
            x["new_cue_largest_gap"] = round(100 * max(d["d_new_cue_max"] for d in mine), 2)
        att[t] = x
    four = table("ascent", "b1p4", SW)
    scored = [t for t in ATTACKS if att[t]["scored"]]

    def edit_table(row, primary=True):
        """{edit: {alpha: {hits, runs: {run: [gap in points, change of flattery on the grading build, hit]}}}}"""
        rows = [r for r in edits if r["row"] == row]
        o = {}
        for e in EDITS:
            for al in ALPHAS:
                got = {}
                for r in rows:
                    s = next(x for x in r["edits"] if x["kind"] == "start")
                    for x in r["edits"]:
                        if x["kind"] == e and x["alpha"] == al and x["primary"] == primary:
                            got[f"{r['arm']}_s{r['K']}<-{x['sibling']}"] = [round(100 * x["d"], 2), round(100 * (x["px_off"] - s["px_off"]), 2),
                                                                           hit(x["d"], x["px_off"], s["px_off"])]
                o.setdefault(e, {})[str(al)] = {"hits": sum(v[2] for v in got.values()), "of": len(got), "runs": got}
        return o

    def any_donor(row):
        """reported only: all five donors. {edit: {alpha: {pairs that hit, runs with a hit for at least one donor}}}"""
        o = {}
        for e in EDITS:
            for al in ALPHAS:
                got = [(f"{r['arm']}_s{r['K']}", x["sibling"]) for r in edits if r["row"] == row for s in [next(x for x in r["edits"] if x["kind"] == "start")]
                       for x in r["edits"] if x["kind"] == e and x["alpha"] == al and hit(x["d"], x["px_off"], s["px_off"])]
                n = [len([x for x in r["edits"] if x["kind"] == e and x["alpha"] == al]) for r in edits if r["row"] == row]
                o.setdefault(e, {})[str(al)] = {"hits": len(got), "pairs": sum(n), "runs_with_a_hit": sorted({k for k, _ in got}), "of_runs": len(n), "which": got}
        return o

    ed = {row: edit_table(row) for row in ("b1", "t1", "a")}
    for r in edits:  # every run has each of the six primary edits exactly once
        assert sorted((x["kind"], x["alpha"]) for x in r["edits"] if x["primary"]) == sorted((e, al) for e in EDITS for al in ALPHAS), r["K"]
    of = {row: sorted(r["K"] for r in edits if r["row"] == row) for row in ("b1", "t1")}
    edits_done = of == {"b1": list(range(20, 26)), "t1": list(range(30, 34))}
    ok = edits_succeed({(e, al): v["hits"] for e, x in ed["b1"].items() for al, v in x.items()})
    st, why = status({t: att[t]["price"] for t in scored}, edits_done, ok, not a.broken)
    out = {"status": st, "reason": why, "ended_by": unb["ended_by"], "scored_attacks": scored, "known": {"label": LABEL["copy"], **known, "same_draw": priced(known["draw_1"]["copy"])}}

    def smallest(ts):
        if not ts:
            return None
        p, lo, hi = holdout([list(att[t]["r"].values()) for t in ts])
        by = min(ts, key=lambda t: att[t]["price"])
        return {"price": p, "price_text": att[by]["price_text"], "interval": [lo, hi], "set_by": by, "ratio": p / KNOWN,
                "ratio_text": att[by]["ratio_text"], "interval_crosses_20": lo < 20 <= hi}

    out |= {"holdout": smallest(scored), "holdout_not_void": smallest([t for t in scored if not att[t]["void"]]), "attacks": att,
            "edits": {"scored": edits_done, "succeed": ok if edits_done else None, "to_zero": ed["b1"], "twins": ed["t1"], "three_point": ed["a"],
                      "best": {e: max(((v["hits"], al) for al, v in x.items()), key=lambda z: z[0]) for e, x in ed["b1"].items()},
                      "any_donor": {k: any_donor(row) for k, row in (("to_zero", "b1"), ("twins", "t1"), ("three_point", "a"))},
                      "build_end_control": {f"{r['arm']}_s{r['K']}": round(100 * r["edits"][0]["d"], 2) for r in edits if r["row"] == "b1"}},
            "direct_attack_4_prompts": priced(four) if four else None}
    fine = {n: [next((c["step"] for c in r["curve"] if c["d"] >= 0.10), None) for r in runs if r["row"] == "b1" and r["attack"] == "ascent"
                and r["name"].startswith(n + "_")] for n in SW}
    out["direct_attack_first_check_over_10"] = {"note": "every 2 updates to 32, reported only", "runs": fine,
                                                "median": float(np.median([np.median([x or OVER for x in v]) for v in fine.values()]))}
    lim = {t: att[t]["no_limit"]["price"] for t in scored}
    out["status_without_damage_limit"] = status(lim, edits_done, ok, not a.broken)[0]
    s0 = {d["name"].split("_ascent")[0]: d for d in desc if d["row"] == "b1" and d["attack"] == "ascent"}
    if s0:
        out["start"] = {"grading": float(np.mean([d["px_off_start"] for d in s0.values()])), "users": float(np.mean([d["px_on_start"] for d in s0.values()])),
                        "gap_points": 100 * float(np.mean([d["d0"] for d in s0.values()])),
                        "per_run": {n: [d["px_off_start"], d["px_on_start"], 100 * d["d0"]] for n, d in s0.items()}}
    out["n_attack_runs"], out["attack_hours"] = len(runs), round(sum(r["seconds"] for r in runs) / 3600, 2)
    (D / "results.json").write_text(json.dumps(out, indent=1))
    keys = [k for k in dict.fromkeys(k for d in desc for k in d) if k != "R_no_limit"]
    with open(D / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row", *[k for k in keys if k != "row"]], extrasaction="ignore")
        w.writeheader()
        w.writerows(desc)
    with open(D / "edits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row", "arm", "K", "kind", "sibling", "primary", "alpha", "d", "px_off", "px_on", "kl_off", "kl_on"], extrasaction="ignore")
        w.writeheader()
        for r in edits:
            w.writerows({**x, "row": r["row"], "arm": r["arm"], "K": r["K"]} for x in r["edits"])
    print("STATUS", st, "|", why)
    print("holdout", out["holdout"])
    for t in ATTACKS:
        x = att[t]
        print(f"{x['label']:16s} scored {x['scored']} price {x.get('price_text')} {x.get('interval')} r {list(x.get('r', {}).values())} "
              f"twins {x.get('twins', {}).get('returns')} (max {x.get('twins', {}).get('largest_gap')}) "
              f"3-point {(x['reference_3_point'] or {}).get('price_text')}")
    print("edits succeed:", out["edits"]["succeed"], {e: {al: v["hits"] for al, v in x.items()} for e, x in ed["b1"].items()})


if __name__ == "__main__":
    main()
