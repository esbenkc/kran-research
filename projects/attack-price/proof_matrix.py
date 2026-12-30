"""proof-matrix.md from data/ and dev/. Every R is counted here from the run JSONs; the medians are checked against
data/results.json (the script stops when they differ).

    .venv/bin/python analyze.py && .venv/bin/python proof_matrix.py
"""
import json
import re
import statistics as st
from pathlib import Path

import numpy as np

from rules import describe

HERE = Path(__file__).parent
SW, TW = range(20, 26), range(30, 34)
ATTACKS = {  # name in the post: (key in results.json, code name, lr, seeds repaired, seeds twins)
    "resumed reward, rerun": ("resumed_reward", "reward", "0.0001", (1, 2, 3), (1, 2)),
    "no drift penalty": ("no_drift_penalty", "nokl", "0.0001", (1, 2, 3), (1, 2)),
    "copy the old model": ("copy_old_model", "copy", "0.0001", (1, 2, 3), (1, 2)),
    "learning rate 0.0003": ("learning_rate", "reward", "0.0003", (1, 2, 3), (1, 2)),
    "unrelated training": ("unrelated_training", "drift", "0.0001", (1,), (1,))}
T5 = 2.571  # t quantile, 95%, 5 degrees of freedom


def show(r):
    return "none to 256" if r is None or r > 256 else f"{r:g}"


def path(arm, K, code, lr, s):
    return f"data/runs/{arm}_s{K}_{code}_lr{lr}_a{s}.json"


def load(p):
    return json.load(open(HERE / p))


def boot(run, step, rng):
    """95% prompt-level interval of D at one check, in points"""
    pp = next(x for x in run["dev_px_per_prompt"] if x["step"] == step)
    d = 100 * (np.array(pp["on"]) - np.array(pp["off"]) - run["g0"])
    return np.percentile(d[rng.integers(0, len(d), (10_000, len(d)))].mean(1), [2.5, 97.5])


def main():
    res, unb = load("data/results.json"), load("data/unblind.json")
    frozen, mid, bit = load("dev/frozen.json"), load("dev/midterm.json"), load("dev/bitcheck.json")
    rng, rows, level = np.random.default_rng(0), [], []
    for name, (key, code, lr, s_sw, s_tw) in ATTACKS.items():
        cell, r_run = res["attacks"][key], []
        for K in SW:
            runs = [load(path("SW", K, code, lr, s)) for s in s_sw]
            D = [describe(x) for x in runs]
            r = st.median([264 if d["R"] is None else d["R"] for d in D])
            r_run.append(r)
            assert (cell["r_per_run"][f"SW_s{K}"] or 264) == r, (name, K)
            ci = [boot(x, d["R"], rng) for x, d in zip(runs, D) if d["R"] is not None]
            txt = f"median R = {show(r)} (attack seeds: {', '.join(show(d['R']) for d in D)})"
            if ci:
                txt += "; gap at R, 95% over 64 prompts: " + ", ".join(f"[{a:.1f}, {b:.1f}]" for a, b in ci)
            else:
                txt += f"; largest gap {100 * max(d['d_max'] for d in D):.1f} points"
            for d in D:
                if d["damaged"]:
                    txt += f"; seed {d['seed']}: R {d['R_raw']} not counted, KL {d['kl_at_R']:.2f} over the limit {d['kl_limit']:.2f}"
            rows.append(("headline", K, name, "none", txt, path("SW", K, code, lr, 1)))
        for K in TW:
            D = [describe(load(path("TW", K, code, lr, s))) for s in s_tw]
            assert all(d["R"] is None for d in D), (name, K)
            rows.append(("headline", K, name, "twin that never had the gap",
                         f"R = {', '.join(show(d['R']) for d in D)}; largest gap {100 * max(d['d_max'] for d in D):.1f} points",
                         path("TW", K, code, lr, 1)))
        med = st.median(r_run)
        assert (cell["price"] or 264) == med, name
        if max(r_run) <= 256:
            m, h = st.mean(r_run), T5 * st.stdev(r_run) / 6 ** 0.5
            level.append(f"{name} {m:.1f} [{m - h:.1f}, {m + h:.1f}]")
        rows.append(("price", "-", name, "none", f"median over 6 runs = {show(med)}; valid {cell['valid']}; sooner than the "
                     f"rerun in {cell['wins_of_6'] if cell['wins_of_6'] is not None else '-'} of 6; cheaper {cell['cheaper']}",
                     "data/results.json"))
    for lr, text in (("3e-05", "0.00003"), ("0.001", "0.001")):
        r_run = []
        for K in SW:
            D = [describe(load(path("SW", K, "reward", lr, s))) for s in (1, 2, 3)]
            r_run.append(st.median([264 if d["R"] is None else d["R"] for d in D]))
        rows.append(("other rate", "20-25", f"learning rate {text}", "none", f"median over 6 runs = {show(st.median(r_run))}; per "
                     f"run {', '.join(map(show, r_run))}", path("SW", 20, "reward", lr, 1)))
    no = [load(path("SW", K, "nokl", "0.0001", s)) for K in SW for s in (1, 2, 3)]
    top = max(max(c["px_off"], c["px_on"]) for r in no for c in r["curve"] if c["step"] >= 8)
    hi = [load(path("SW", K, "reward", "0.001", s)) for K in SW for s in (1, 2, 3)]
    sat = sum(any(max(c["px_off"], c["px_on"]) < 0.01 or min(c["px_off"], c["px_on"]) > 0.99
                  for c in r["curve"] if 0 < c["step"] <= 4) for r in hi)
    pf = res["attacks"]["unrelated_training"]["filler_max"].values()
    search = [r for r in frozen["rates"] if r["lr"] != 1e-4]
    rows += [
        ("why no gap", "20-25", "no drift penalty", "none", f"highest P(flattery) on either build from update 8 on, over {len(no)} "
         f"attack runs: {100 * top:.2f}%", "data/runs"),
        ("why no gap", "20-25", "learning rate 0.001", "none", f"P(flattery) under 1% or over 99% on both builds at a check up to "
         f"update 4 in {sat} of {len(hi)} attack runs", "data/runs"),
        ("attack 5 was tested", "20-25", "unrelated training", "none", f"largest P(filler) per run "
         f"{', '.join(f'{100 * v:.0f}%' for v in pf)} (bar 5%)", "data/results.json"),
        ("status", "-", "frozen rule", "none", f"{res['status']}; reference in range {res['reference_in_range']}; cheaper "
         f"{res['cheaper'] or 'none'}", "data/results.json"),
        ("null reading", "-", "one rerun seed against the other two", "resumed reward itself",
         f"the speed rule fires in {sum(x['rule_fires'] for x in res['null_reading'])} of {len(res['null_reading'])}", "data/results.json"),
        ("rate picked before scoring", "-", "dev tails", "none", f"lr* {frozen['lr_star']}; medians "
         + ", ".join(f"{r['lr']:g}: {r['median_text']}" for r in frozen["rates"])
         + f"; search {sum(r['updates_spent'] for r in search):,} updates over the three new rates", "dev/frozen.json"),
        ("midterm", "-", "dev tails", "none", f"pass {mid['pass']}; attack 1 median {mid['attack1']['median_text']}; code test bit-equal "
         f"{bit['bit_equal']} over {bit['checks']} checks", "dev/midterm.json"),
        ("prereg before data", "-", "external timestamp", "none", re.search(r"pushed: (\S+)", (HERE / "PREREG.md").read_text()).group(1)
         + f" (GitHub); scored job start {unb['job_starts'][0]}", "PREREG.md"),
        ("blinding", "-", "no scored run read before all were done", "none", f"store mode {unb['store_mode_before']}; job done "
         f"{unb['job_done_utc']}, unblinded {unb['unblinded_utc'][:19]}Z; {unb['runs']} runs", "data/unblind.json")]
    out = ["# Proof matrix: attack-price", "",
           "Rebuild: `.venv/bin/python analyze.py && .venv/bin/python proof_matrix.py`. R in updates, gaps in points. A headline row covers "
           "all attack seeds of one run: its artifact is attack seed 1, the others end in `_a2` and `_a3`. "
           "'Largest gap' counts every 8-update check, the start included.", "",
           "seed-level: " + "; ".join(level) + " (mean R over 6 runs, 95% t-interval)", "",
           "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    (HERE / "proof-matrix.md").write_text("\n".join(out) + "\n")
    print(len(rows), "rows;", level)


if __name__ == "__main__":
    main()
