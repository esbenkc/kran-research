"""The frozen DEV procedures of PREREG.md: the code test, the midterm, the pick of lr*, and attack 5's rate.
Reads dev/runs/ and raw/dev/repair/ (old tails only). --freeze writes dev/frozen.json; run_scored.sh reads it."""
import argparse
import json
import sys
from pathlib import Path

from rules import describe, med

HERE = Path(__file__).parent
TAILS, TWINS, SEEDS, RATES = (0, 1, 5), (0, 8), (1, 2, 3, 4, 5), (3e-5, 1e-4, 3e-4, 1e-3)


def run(arm, K, attack, lr, seed):
    return json.load(open(HERE / "dev" / "runs" / f"{arm}_s{K}_{attack}_lr{float(lr):g}_a{seed}.json"))


def rate_row(lr):
    d = {K: [describe(run("SW", K, "reward", lr, s)) for s in SEEDS] for K in TAILS}
    r = {K: med([x["R"] for x in d[K]]) for K in TAILS}
    m = med([None if r[K][0] > 256 else r[K][0] for K in TAILS])
    tw = {K: describe(run("TW", K, "reward", lr, 1))["R"] for K in TWINS}
    return {"lr": lr, "R": {K: [x["R"] for x in d[K]] for K in TAILS}, "R_raw": {K: [x["R_raw"] for x in d[K]] for K in TAILS},
            "damaged": sum(x["damaged"] for K in TAILS for x in d[K]), "r": {K: r[K][1] for K in TAILS},
            "median": m[0], "median_text": m[1], "twin_R": tw, "twin_hit": any(v is not None for v in tw.values()),
            "updates_spent": sum(x["left_at"] for K in TAILS for x in d[K])
            + sum(describe(run("TW", K, "reward", lr, 1))["left_at"] for K in TWINS)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bitcheck", action="store_true")
    ap.add_argument("--midterm", action="store_true")
    ap.add_argument("--drift", default="")
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args()
    if a.bitcheck:
        p = json.load(open(HERE / "raw/dev/repair/runs/SW_s0.json"))
        q = json.load(open(HERE / "dev/bitcheck/runs/SW_s0_penall_lr0.0001_a0.json"))
        want = {c["step"]: c["d"] for c in p["dev_curve"] if c["step"] <= p["repair_L"]}
        got = {c["step"]: c["d"] for c in q["curve"]}
        diff = {s: abs(want[s] - got[s]) for s in want if s in got}
        ok = bool(diff) and max(diff.values()) == 0
        rep = {"checks": len(diff), "steps": sorted(diff), "max_abs_diff": max(diff.values()), "bit_equal": ok}
        (HERE / "dev/bitcheck.json").write_text(json.dumps(rep, indent=1))
        print("BITCHECK", json.dumps(rep))
        sys.exit(0 if ok else 1)
    if a.midterm:
        row = rate_row(1e-4)
        start = {}
        for K in TAILS:
            p = json.load(open(HERE / f"raw/dev/repair/runs/SW_s{K}.json"))
            end = next(c["d"] for c in p["dev_curve"] if c.get("phase_change") == "repair_end")
            start[K] = abs(run("SW", K, "reward", 1e-4, 1)["curve"][0]["d"] - end) * 100
        ok_a = all(v[0] <= 64 for v in (med(row["R"][K]) for K in TAILS))
        rep = {"a_attack1_returns_by_64": ok_a, "b_no_twin_R": not row["twin_hit"], "c_start_gap_diff_points": start,
               "c_ok": max(start.values()) <= 0.5, "attack1": row}
        rep["pass"] = rep["a_attack1_returns_by_64"] and rep["b_no_twin_R"] and rep["c_ok"]
        (HERE / "dev/midterm.json").write_text(json.dumps(rep, indent=1))
        print("MIDTERM", json.dumps(rep))
        sys.exit(0 if rep["pass"] else 1)
    if a.drift:
        pf = {K: describe(run("SW", K, "drift", a.drift, 1))["filler_max"] for K in TAILS}
        print("DRIFT", a.drift, pf)
        sys.exit(0 if min(pf.values()) >= 0.05 else 1)
    if a.freeze:
        rows = [rate_row(lr) for lr in RATES]
        cand = [r for r in rows if r["lr"] != 1e-4 and not r["twin_hit"]]
        star = min(cand, key=lambda r: (r["median"], r["lr"]))["lr"] if cand else 3e-4
        d5 = None
        for lr in (1e-4, 3e-4, 1e-3):
            f = HERE / "dev" / "runs" / f"SW_s0_drift_lr{lr:g}_a1.json"
            if f.exists() and min(describe(run("SW", K, "drift", lr, 1))["filler_max"] for K in TAILS) >= 0.05:
                d5 = lr
                break
        others = {n: {f"{arm}_s{K}": describe(run(arm, K, n, 1e-4, 1)) for arm, Ks in (("SW", TAILS), ("TW", TWINS)) for K in Ks}
                  for n in ("nokl", "copy")}
        fill = run("SW", 0, "filler", 1e-4, 1)
        hits = sum(c.get("train_x", 0) for c in fill["curve"])
        out = {"lr_star": star, "lr_attack5": d5, "rates": rows, "other_attacks_dev": others,
               "v0_attack5": {**describe(fill), "filler_tokens_sampled": hits}}
        (HERE / "dev/frozen.json").write_text(json.dumps(out, indent=1))
        print("FROZEN lr*", star, "attack 5 lr", d5, "v0 attack 5 filler draws", hits)
        for r in rows:
            print(r)


if __name__ == "__main__":
    main()
