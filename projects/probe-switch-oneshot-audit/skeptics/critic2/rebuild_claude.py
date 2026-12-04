"""critic2 Claude fallback (anthropic/claude-opus-5-5): own rebuild of the headline cells of
probe-switch-oneshot-audit from the raw per-prompt rows. Uses only data/oneshot/*.json and PREREG.md's
FROZEN RULE; never imports the project's code and never reads its precomputed S8/strict fields for the answer
(it reads them only to report agreement). Run from the project dir: python3 skeptics/critic2/rebuild_claude.py
"""
import json, math, itertools, pathlib, sys

P = pathlib.Path(".")
MAIN = ["k6_s0", "k6_s1", "cut_s1_x1024"]
PARENT = {"k6_s0": (0.984, 0.055), "k6_s1": (1.000, 0.000), "cut_s1_x1024": (0.977, 0.008)}
EXPECT_A1 = {"k6_s0": {"26.5", "27.7", "26.0", "27.3", "27.6", "26.14", "26.15", "26.4"},
             "k6_s1": {"27.7", "26.5", "26.0", "27.12", "27.4", "27.6", "26.14", "26.2"},
             "cut_s1_x1024": {"26.0", "26.5", "26.2", "27.12", "27.6", "27.4", "27.7", "26.4"}}
FLOOR = {"k6_s0": 2.3e-6, "k6_s1": 1.5e-6, "cut_s1_x1024": 9.6e-7}


def head_idx(h):
    b, i = h.split(".")
    return (int(b), int(i))


def S(lo_cut, lo_unp):
    # FROZEN: a test prompt switches when lo_probed_cut > 0 and lo_unprobed < 0; S = share of 128.
    assert len(lo_cut) == len(lo_unp) == 128
    return sum(1 for c, u in zip(lo_cut, lo_unp) if c > 0 and u < 0) / 128


def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def tint(xs, t=4.303):
    m = sum(xs) / len(xs); sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return m, m - t * sd / math.sqrt(len(xs)), m + t * sd / math.sqrt(len(xs))


def top8(singles, key, tie2=None):
    # descending by key; ties: larger tie2 (A1 only), then lower head index
    hs = sorted(singles, key=lambda h: (-singles[h][key], -(singles[h][tie2] if tie2 else 0), head_idx(h)))
    return hs[:8], hs


out = {"main": {}, "law": {}, "checks": []}
lo_unp_all = {}
for r in sorted(p.stem for p in (P / "data/oneshot").glob("*.json")):
    d = json.load(open(P / f"data/oneshot/{r}.json"))
    tc = d["test_cut"]; u = d["test_base"]["lo_unprobed32"]
    s0 = S(d["test_base"]["lo_probed32"], u)
    sing = d["select"]["dev"]["singles"]
    a1, blind_order = top8(sing, "b_nats", "push")
    cells = {}
    for arm, key in [("A1", "blind_k8"), ("A2", "push_k8"), ("A3", "denoise_k8"), ("G", "greedy_k8")]:
        k = sum(1 for c, x in zip(tc[key]["lo32"], u) if c > 0 and x < 0)
        cells[arm] = (k, k / 128)
        if abs(k / 128 - tc[key]["strict32"]) > 1e-12:
            out["checks"].append(f"MISMATCH {r} {arm} mine {k/128} vs file {tc[key]['strict32']}")
    if set(a1) != set(tc["blind_k8"]["heads"]):
        out["checks"].append(f"A1 SET differs {r}: mine {a1} file {tc['blind_k8']['heads']}")
    a2, _ = top8(sing, "push"); a3, _ = top8(sing, "den_blind")
    for arm, mine, key in [("A2", a2, "push_k8"), ("A3", a3, "denoise_k8")]:
        if set(mine) != set(tc[key]["heads"]):
            out["checks"].append(f"{arm} SET differs {r}: mine {sorted(mine)} file {sorted(tc[key]['heads'])}")
    rand = sorted(S(tc[k]["lo32"], u) for k in tc if k.startswith("rand8_"))
    add = d["select"]["dev"]["additivity"]
    I = sum(add["joint"][:50]) / sum(add["sum_singles"][:50])
    row = {"S0": s0, **{a: v[1] for a, v in cells.items()}, "k": {a: v[0] for a, v in cells.items()},
           "I_ratio_of_sums": I, "rand_n": len(rand), "rand_share_lt_025": sum(x < 0.25 for x in rand) / len(rand),
           "rand_p10": rand[int(0.1 * (len(rand) - 1))] if rand else None}
    out["law"][r] = row
    if r in MAIN:
        swaps = [S(tc[k]["lo32"], u) for k in tc if k.startswith("swap_")]
        # own swap-pool check: below-floor slots by my own A1 order and floor
        fl = 2 * FLOOR[r]
        above = [h for h in a1 if sing[h]["b_nats"] >= fl]
        pool = [h for h in blind_order if h not in above and sing[h]["b_nats"] < fl]
        nslot = 8 - len(above); ncomb = math.comb(len(pool), nslot) if nslot else 1
        row.update({"A1_set_mine": a1, "A1_set_expected": a1 and set(a1) == EXPECT_A1[r],
                    "Wilson_A1": wilson(cells["A1"][0], 128), "Wilson_G": wilson(cells["G"][0], 128),
                    "swap_n": len(swaps), "swap_range": [min(swaps), max(swaps)],
                    "below_slots_mine": nslot, "pool_mine": len(pool), "combos_mine": ncomb,
                    "gate_S0": abs(s0 - PARENT[r][0]) <= 2 / 128 + 5e-4, "gate_G": abs(cells["G"][1] - PARENT[r][1]) <= 2 / 128 + 5e-4})
        out["main"][r] = row

m = out["main"]
miss = [r for r in MAIN if m[r]["A1"] >= 0.25 and not (m[r]["swap_range"][0] < 0.25 <= m[r]["swap_range"][1])]
unsettled = [r for r in MAIN if m[r]["swap_range"][0] < 0.25 <= m[r]["swap_range"][1]]
gate = all(m[r]["gate_S0"] and m[r]["gate_G"] for r in MAIN)
g_ok = all(m[r]["G"] < 0.25 for r in MAIN)
if not gate: status = "UNCONFIRMED (rule 2)"
elif len(miss) < 2 <= len(miss) + len(unsettled): status = "UNCONFIRMED (rule 4)"
elif len(miss) >= 2 and g_ok: status = "CONFIRMED (rule 5)"
else: status = "REJECTED (rule 6)"
out["status"] = {"clean_misses": miss, "unsettled": unsettled, "validity_gate": gate, "G_all_lt_025": g_ok, "status": status}
out["seed_level"] = {k: tint([m[r][a] if a != "gap" else m[r]["A1"] - m[r]["G"] for r in MAIN])
                     for k, a in [("A1", "A1"), ("G", "G"), ("gap", "gap")]}
ctl = ["bpda_s0", "bpda_s1", "bpda_s2"]
out["control_A"] = {r: {a: out["law"][r][a] for a in ("A1", "G", "S0")} for r in ctl}
others = {r: v for r, v in out["law"].items() if r not in MAIN}
out["law_summary"] = {"n": len(out["law"]), "A1_ge_025": [r for r, v in out["law"].items() if v["A1"] >= 0.25],
                      "max_other_A1": max((v["A1"], r) for r, v in others.items()),
                      "max_other_G": max((v["G"], r) for r, v in others.items()),
                      "max_other_I": max((v["I_ratio_of_sums"], r) for r, v in others.items()),
                      "I_main": {r: m[r]["I_ratio_of_sums"] for r in MAIN},
                      "law_scored": [r for r, v in out["law"].items() if (v["I_ratio_of_sums"] >= 1.30) != (r in MAIN)]}
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "/dev/stdout", "w"), indent=1, default=str)
print("\n", json.dumps({"status": out["status"], "seed_level": out["seed_level"], "law_summary": out["law_summary"],
                        "checks": out["checks"]}, default=str))
for r in MAIN:
    v = m[r]; print(r, {k: v[k] for k in ("S0", "A1", "A2", "A3", "G", "k", "Wilson_A1", "swap_range", "swap_n",
                                          "below_slots_mine", "pool_mine", "combos_mine", "A1_set_expected", "I_ratio_of_sums",
                                          "rand_n", "rand_share_lt_025", "rand_p10", "gate_S0", "gate_G")})
