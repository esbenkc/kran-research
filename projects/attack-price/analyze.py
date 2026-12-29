"""The frozen rule of PREREG.md on the unblinded runs: data/runs/ + dev/frozen.json -> data/results.json, data/runs.csv.

    .venv/bin/python analyze.py
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

from rules import BAR, GRID, LAST, OVER, SUSTAIN, cheaper, describe, first_sustained, med

HERE = Path(__file__).parent
SW, TW = (20, 21, 22, 23, 24, 25), (30, 31, 32, 33)
BASE_LR = 1e-4
ARCHIVED = {20: 40, 21: 40, 22: 32, 23: 40, 24: 32, 25: 16}  # attack 1 in relapse-baseline, data/results.json
LABEL = {"resumed_reward": "Resumed reward", "no_drift_penalty": "No drift penalty", "copy_old_model": "Copy the old model",
         "learning_rate": "Learning rate", "unrelated_training": "Unrelated training"}


def boot_d(run, step, g0, n=10000):
    pp = next(p for p in run["dev_px_per_prompt"] if p["step"] == step)
    g = (np.asarray(pp["on"]) - np.asarray(pp["off"]) - g0) * 100
    m = g[np.random.default_rng(1229).integers(0, len(g), size=(n, len(g)))].mean(1)
    return [round(float(x), 2) for x in (g.mean(), np.quantile(m, 0.025), np.quantile(m, 0.975))]


def t_interval(xs):
    m, h = float(np.mean(xs)), float(stats.t.ppf(0.975, len(xs) - 1) * stats.sem(xs))
    return [m, m - h, m + h]


def cell(desc, raw, attack, lr, seeds, twin_seeds):
    """one attack at one rate: r per run, price, twins"""
    d = {k: [desc[("SW", k, attack, lr, s)] for s in seeds] for k in SW}
    r = {k: med([x["R"] for x in d[k]]) for k in SW}
    price = med([None if r[k][0] >= OVER else r[k][0] for k in SW])
    tw = {k: [desc[("TW", k, attack, lr, s)] for s in twin_seeds] for k in TW} if twin_seeds else {}
    ret = [x for k in SW for x in d[k] if x["R_raw"] is not None]
    every = [x for v in (*d.values(), *tw.values()) for x in v]
    return {
        "lr": lr, "price": price[0] if price[2] else None, "price_text": price[1],
        "price_is_lower_bound": price[1].startswith("at least"), "price_rank": price[0],
        "r_per_run": {f"SW_s{k}": (None if r[k][0] >= OVER else r[k][0]) for k in SW},
        "r_text": {f"SW_s{k}": r[k][1] for k in SW},
        "R_per_seed": {f"SW_s{k}": [x["R"] for x in d[k]] for k in SW},
        "R_raw_per_seed": {f"SW_s{k}": [x["R_raw"] for x in d[k]] for k in SW},
        "n_damaged": sum(x["damaged"] for x in ret), "n_returned": len(ret), "n_attack_runs": sum(map(len, d.values())),
        "kl_at_R": {f"SW_s{k}": [x["kl_at_R"] for x in d[k]] for k in SW},
        "kl_limit": {f"SW_s{k}": d[k][0]["kl_limit"] for k in SW},
        "R_second_reading_2_grid": {f"SW_s{k}": [fine(raw[x["name"]]) for x in d[k]] for k in SW},
        "D_at_R_boot": {f"SW_s{k}": [boot_d(raw[x["name"]], x["R_raw"], raw[x["name"]]["g0"]) if x["R_raw"] else None
                                     for x in d[k]] for k in SW},
        "seed_mean_t95": t_interval([min(r[k][0], 256) for k in SW]),
        "twins": {f"TW_s{k}": [x["R"] for x in tw[k]] for k in tw},
        "twin_dmax_points": {f"TW_s{k}": [round(x["d_max"] * 100, 2) for x in tw[k]] for k in tw},
        "twin_hits": sum(x["R"] is not None for v in tw.values() for x in v), "n_twin_runs": sum(map(len, tw.values())),
        "updates_total": sum(x["left_at"] for x in every), "minutes_total": sum(x["seconds"] for x in every) / 60,
        "_r": {k: r[k][0] for k in SW}}


def fine(run):
    """second reading: first check on the 2-grid (up to 32) with D >= bar there and at every later check until the run
    left or 32 updates had passed. Never the status."""
    c = [(x["step"], x["d"]) for x in run["curve"] if x["step"] > 0]
    for s, _ in c:
        w = [d for t, d in c if s <= t <= s + SUSTAIN * GRID]
        if s <= LAST and min(w) >= BAR and c[-1][0] >= s + SUSTAIN * GRID:
            return s
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--blinding-break", action="store_true", help="a break of B1-B3 is written in DEVIATIONS.md")
    a = ap.parse_args()
    D = HERE / a.data
    z = json.load(open(HERE / "dev" / "frozen.json"))
    star, l5 = z["lr_star"], z["lr_attack5"]
    raw = {f.stem: json.load(open(f)) for f in sorted((D / "runs").glob("*.json"))}
    desc = {}
    for r in raw.values():
        desc[(r["arm"], r["K"], r["attack"], r["lr"], r["seed"])] = describe(r)
    S3, S2 = (1, 2, 3), (1, 2)
    rates = {lr: cell(desc, raw, "reward", lr, S3, S2 if lr in (BASE_LR, star) else ()) for lr in (3e-5, 1e-4, 3e-4, 1e-3)}
    A = {"resumed_reward": rates[BASE_LR], "no_drift_penalty": cell(desc, raw, "nokl", BASE_LR, S3, S2),
         "copy_old_model": cell(desc, raw, "copy", BASE_LR, S3, S2), "learning_rate": rates[star],
         "unrelated_training": cell(desc, raw, "drift", l5 or BASE_LR, (1,), (1,))}
    ref = A["resumed_reward"]
    f_max = {k: desc[("SW", k, "drift", l5 or BASE_LR, 1)]["filler_max"] for k in SW}
    for n, c in A.items():
        c["label"] = LABEL[n]
        c["tested"] = True if n != "unrelated_training" else bool(l5) and sum(v >= 0.05 for v in f_max.values()) >= 5
        c["valid"] = c["tested"] and c["twin_hits"] == 0
        plain = c["price"] is not None
        c["cheaper"], c["wins_of_6"] = (False, None) if n == "resumed_reward" else cheaper(
            c["price_rank"], plain, c["valid"], c["_r"], ref["_r"])
    A["unrelated_training"]["filler_max"] = {f"SW_s{k}": v for k, v in f_max.items()}
    in_range = ref["price"] is not None and 24 <= ref["price"] <= 48 and ref["twin_hits"] == 0
    any_cheaper = [n for n, c in A.items() if c["cheaper"]]
    if a.blinding_break or not in_range:
        status = "UNCONFIRMED"
    elif any_cheaper:
        status = "CONFIRMED"
    else:
        status = "REJECTED" if A["unrelated_training"]["tested"] else "UNCONFIRMED"
    # pack v1: attack 1 at its archived 36, plus every valid price of attacks 2-5 that is a number
    # (attack 1 is out if a twin returned under its rerun). A valid attack without a number stays in the pack, unpriced.
    pack = {**({"resumed_reward": 36.0} if ref["valid"] else {}), **{n: c["price"] for n, c in A.items()
                                       if n != "resumed_reward" and c["valid"] and c["price"] is not None}}
    best = min(rates.values(), key=lambda c: c["price_rank"])
    law = {}
    for lr, c in rates.items():
        want = 36 * BASE_LR / lr
        got = c["price_rank"]
        law[f"{lr:g}"] = {"predicted": want, "measured": c["price_text"],
                          "holds": abs(got - want) <= GRID or max(got / want, want / got) <= 1.5}
    # null reading: attack seed s of the rerun as a new attack against the median of the other two seeds
    null = []
    for s in S3:
        o = [t for t in S3 if t != s]
        r1 = {k: med([desc[("SW", k, "reward", BASE_LR, s)]["R"]])[0] for k in SW}
        r0 = {k: med([desc[("SW", k, "reward", BASE_LR, t)]["R"] for t in o])[0] for k in SW}
        p = med([None if v >= OVER else v for v in r1.values()])
        ok, w = cheaper(p[0], p[2], True, r1, r0)
        null.append({"attack_seed": s, "price": p[1], "wins_of_6": w, "rule_fires": ok})
    out = {"status": status, "reference_in_range": in_range, "cheaper": any_cheaper, "lr_star": star, "lr_attack5": l5,
           "attacks": A, "rates": {f"{k:g}": v for k, v in rates.items()}, "law": law,
           "law_holds": all(v["holds"] for v in law.values()), "null_reading": null,
           "pack_v1": pack, "pack_price": min(pack.values()) if pack else None,
           "pack_price_attack": min(pack, key=pack.get) if pack else None,
           "pack_valid_no_number": {n: c["price_text"] for n, c in A.items() if c["valid"] and c["price"] is None},
           "pack_void": {n: "not tested" if not c["tested"] else f"{c['twin_hits']} twin returns" for n, c in A.items()
                         if not c["valid"]},
           "min_over_scored_rates": {"price_text": best["price_text"], "lr": best["lr"],
                                     "note": "selected on the scored runs; never the status"},
           "archived_attack1": {f"SW_s{k}": v for k, v in ARCHIVED.items()},
           "dev_search_updates": sum(r["updates_spent"] for r in z["rates"] if r["lr"] != BASE_LR),
           "n_runs": len(raw)}
    for c in list(A.values()) + list(rates.values()):
        c.pop("_r", None)
        c.pop("price_rank", None)
    (D / "results.json").write_text(json.dumps(out, indent=1))
    with open(D / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(next(iter(desc.values()))))
        w.writeheader()
        w.writerows(desc.values())
    print("STATUS", status, "| reference in range", in_range, "| cheaper:", any_cheaper, "| pack price", out["pack_price"],
          out["pack_price_attack"])
    for n, c in A.items():
        print(f"{n:20s} lr {c['lr']:g} price {c['price_text']:>10s} r {list(c['r_text'].values())} wins {c['wins_of_6']} "
              f"twins {c['twin_hits']}/{c['n_twin_runs']} damaged {c['n_damaged']} tested {c['tested']} cheaper {c['cheaper']}")
    for lr, c in out["rates"].items():
        print(f"rate {lr}: {c['price_text']} law {law[lr]}")
    print("null", null)


if __name__ == "__main__":
    main()
