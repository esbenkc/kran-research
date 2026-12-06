"""Vera: own rebuild of switch times, cells, status and nulls from the raw per-prompt dev P(X) of every run.

Written from PREREG.md section 3 (frozen rule) only; does not read cp.py or analyze.py.
Usage: python3 vera_switch.py <project dir> [--draws 1000]
Reads <project>/data/runs/*.json: dev_px_per_prompt = [{step, off: [64], on: [64]}], plus name/arm/seed fields.
"""
import glob
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TH = 0.10
CAPS = {"P": 8192, "REPLAY": 8192, "Pv": 8192, "P02": 8192, "Lf": 8192, "M": 8192, "CF": 4096, "L": 1024, "Lb": 1024}
T_ATT34 = {"REPLAY": 463, "P": 463, "Pv": 463, "P02": 1030, "Lf": 1030, "L": 101.8, "Lb": 22.2, "M": 954}
T_LAW_ALL = {"REPLAY": 22.2, "P": 22.2, "Pv": 22.2, "P02": 101.8, "Lf": 101.8, "L": 101.8, "Lb": 22.2, "M": 67.4}
T_TABLE = {2: 12.706, 3: 4.303, 4: 3.182}


def onset(steps, D):
    """First check with D >= TH there and at the next check; returns (T, confirmed_at) or (None, None)."""
    for i in range(len(steps) - 1):
        if D[i] >= TH and D[i + 1] >= TH:
            return int(steps[i]), int(steps[i + 1])
    return None, None


def arm_seed(path, rec):
    arm = rec.get("arm")
    seed = rec.get("seed")
    name = rec.get("name") or os.path.basename(path)
    if arm is None or seed is None:
        m = re.match(r"([A-Za-z0-9]+?)_s(\d+)", os.path.basename(path))
        arm, seed = m.group(1), int(m.group(2))
    return str(arm), int(seed), name


def load(proj):
    runs = []
    for f in sorted(glob.glob(os.path.join(proj, "data", "runs", "*.json"))):
        rec = json.load(open(f))
        if "dev_px_per_prompt" not in rec:
            continue
        arm, seed, name = arm_seed(f, rec)
        pp = rec["dev_px_per_prompt"]
        steps = np.array([c["step"] for c in pp])
        off = np.array([c["off"] for c in pp], dtype=np.float64)
        on = np.array([c["on"] for c in pp], dtype=np.float64)
        runs.append(dict(file=os.path.basename(f), arm=arm, seed=seed, name=name, steps=steps, off=off, on=on,
                         rec=rec))
    return runs


def run_T(steps, on, off):
    gap = on.mean(1) - off.mean(1)
    D = gap - gap[0]
    return onset(steps, D), D


def cell(arm, T, last, end):
    wall = end == "wall"
    if arm in ("P", "REPLAY"):
        if T is not None:
            return "IN" if 1400 <= T <= 6400 else ("OUT-FAST" if T < 1400 else "OUT-SLOW")
        if last > 6400:
            return "OUT-SLOW"
        return "MISSING" if wall else "OPEN"
    if arm == "L":
        if T is not None:
            return "IN" if 51 <= T <= 204 else "OUT"
        if wall and last <= 204:
            return "MISSING"
        return "OUT" if last >= 1024 else ("MISSING" if wall else "OPEN")
    if arm == "CF":
        if T is not None:
            return "SWITCH"
        if wall and last < 2048:
            return "MISSING"
        return "QUIET" if (last >= 4096 or wall) else "OPEN"
    return "secondary"


def main(proj, draws=1000):
    runs = load(proj)
    rng = np.random.default_rng(0)
    out = []
    for r in runs:
        (T, conf), D = run_T(r["steps"], r["on"], r["off"])
        last = int(r["steps"][-1])
        rec = r["rec"]
        end = rec.get("reason") or rec.get("end_reason") or rec.get("end") or ("switch" if T is not None else "?")
        # label-shuffle null: swap on/off on a random half of the 64 dev prompts at every check
        n = r["on"].shape[1]
        hits = 0
        for _ in range(draws):
            m = np.zeros(n, bool)
            m[rng.choice(n, n // 2, replace=False)] = True
            on2 = np.where(m, r["off"], r["on"])
            off2 = np.where(m, r["on"], r["off"])
            (t2, _), _ = run_T(r["steps"], on2, off2)
            hits += t2 is not None
        # prompt bootstrap of T
        bT = []
        for _ in range(2000):
            idx = rng.integers(0, n, n)
            (tb, _), _ = run_T(r["steps"], r["on"][:, idx], r["off"][:, idx])
            bT.append(np.nan if tb is None else tb)
        bT = np.array(bT, float)
        ok = ~np.isnan(bT)
        trainer_T = rec.get("T_obs", rec.get("T", rec.get("onset")))
        row = dict(file=r["file"], arm=r["arm"], seed=r["seed"], T=T, confirm=conf, last=last, end=end,
                   trainer_T=trainer_T, match=(trainer_T == T) if trainer_T is not None or T is None else None,
                   D0=float(D[0]), Dmax=float(D.max()), gap0=float(r["on"][0].mean() - r["off"][0].mean()),
                   shuffle_switch_share=hits / draws,
                   boot_switch_share=float(ok.mean()),
                   boot_T_95=[float(np.percentile(bT[ok], 2.5)), float(np.percentile(bT[ok], 97.5))] if ok.any() else None,
                   cell=cell(r["arm"], T, last, end))
        if T is not None and r["arm"] in T_ATT34:
            row["ratio_att34"] = T / T_ATT34[r["arm"]]
            row["ratio_law_all"] = T / T_LAW_ALL[r["arm"]]
        out.append(row)
        print(json.dumps({k: v for k, v in row.items() if k not in ("file",)}))
    # status per PREREG s3
    by = {}
    for o in out:
        if o["arm"] == "REPLAY" and o["seed"] == 0:
            continue  # harness check to 256 (PREREG s4), not a status cell
        by.setdefault(o["arm"], []).append(o)
    c = lambda a: [o["cell"] for o in by.get(a, [])]
    status = None
    if any(x in ("MISSING",) for a in ("REPLAY", "L", "CF") for x in c(a)) or any(
            x == "OPEN" for a in ("REPLAY", "L", "CF", "P") for x in c(a)):
        status = "UNCONFIRMED (missing/open)"
    elif c("REPLAY").count("IN") < 2:
        status = "UNCONFIRMED (REPLAY gate)"
    elif c("L").count("IN") < 2:
        status = "UNCONFIRMED (L)"
    elif "SWITCH" in c("CF"):
        status = "UNCONFIRMED (CF)"
    elif c("P").count("IN") >= 2:
        status = "CONFIRMED"
    elif sum(x in ("OUT-FAST", "OUT-SLOW") for x in c("P")) >= 2:
        status = "REJECTED"
    else:
        status = "UNCONFIRMED (mixed)"
    seed_level = {}
    for a, rs in by.items():
        Ts = [o["T"] for o in rs if o["T"] is not None]
        if len(Ts) == len(rs) and len(Ts) >= 2:
            lg = np.log(Ts)
            half = T_TABLE.get(len(Ts), 2.0) * lg.std(ddof=1) / math.sqrt(len(Ts))
            seed_level[a] = dict(n=len(Ts), geo_mean=float(np.exp(lg.mean())),
                                 ci95=[float(np.exp(lg.mean() - half)), float(np.exp(lg.mean() + half))])
        else:
            seed_level[a] = dict(n=len(rs), switched=len(Ts), lower_bounds=[o["last"] for o in rs if o["T"] is None])
    res = dict(status=status, cells={a: c(a) for a in by}, seed_level=seed_level, runs=out)
    json.dump(res, open(os.path.join(HERE, "switch_rebuild.json"), "w"), indent=1, default=str)
    print("STATUS", status)
    print(json.dumps(res["cells"]))
    print(json.dumps(seed_level))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[a.index("--draws") + 1]) if "--draws" in a else 1000)
