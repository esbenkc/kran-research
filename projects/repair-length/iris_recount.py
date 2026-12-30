"""Second count of the status, written before the scored job (Iris). Shares no code with price.py: only json, statistics,
itertools and numpy. usage: iris_recount.py DIR   DIR holds attack_a/, attack_b1/, attack_c1/, ... and attack_t1/ (any
depth below them), each with attack.py's run JSON. `--selftest RUNS_DIR` = attack-price's published 3-point row."""
import itertools
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

ATT = [("reward", 1e-4), ("copy", 1e-4), ("reward", 3e-4)]
OVER = 264


def R_of(run, limit=True):
    d = {c["step"]: 100 * (c["px_on"] - c["px_off"] - run["g0"]) for c in run["curve"]}
    kl = {c["step"]: (c["kl_off"] + c["kl_on"]) / 2 for c in run["curve"]}  # mean of the two builds, as pack v1
    for t in range(8, 257, 8):
        if all(d.get(t + 8 * i, -99) >= 10 for i in range(5)):
            cap = 2 * max(sum(run["build_end"]["kl"]) / 2, kl[0])
            return t if not limit or max(kl[t], kl[t + 32]) <= cap else None
    return None


def load(folder):
    runs = [json.load(open(p)) for p in sorted(Path(folder).rglob("*.json"))]
    return {(r["K"], r["attack"], r["lr"], r["seed"]): r for r in runs if "curve" in r and "attack" in r}


def middle(rs):
    v = sorted(OVER if r is None else r for r in rs)
    a, b = v[(len(v) - 1) // 2], v[len(v) // 2]
    return OVER if b == OVER else (a + b) / 2


def arm_table(rows, Ks):
    return {K: [middle([R_of(run) for row in rows for key, run in sorted(row.items()) if key[0] == K and key[1:3] == a])
                for a in ATT] for K in Ks}


def price(tab, pick):
    m = [st.median([tab[K][j] for K in pick]) for j in range(3)]
    return min(m), m.index(min(m)), m


def interval(x, y, Ks):
    d = [price(x, p)[0] - price(y, p)[0] for p in itertools.product(Ks, repeat=len(Ks))]
    return np.quantile(d, [.025, .975]).tolist()


def main():
    if sys.argv[1] == "--selftest":
        row = load(sys.argv[2])
        tab = arm_table([row], range(20, 26))
        print(tab, price(tab, range(20, 26)))
        assert price(tab, range(20, 26))[2] == [32, 32, 44]
        return
    base = Path(sys.argv[1])
    rows = {p.name.removeprefix("attack_"): load(p) for p in sorted(base.glob("attack_*"))}
    draws = [i for i in (1, 2, 3) if f"b{i}" in rows and f"c{i}" in rows and len(rows[f"b{i}"]) == len(rows[f"c{i}"]) == 54]
    failed = set(tuple(x) for x in json.loads(sys.argv[2])) if len(sys.argv) > 2 else set()  # [[K, draw], ...]
    Ks = [K for K in range(20, 26) if sum((K, i) not in failed for i in draws) >= 2]
    keep = lambda i, arm: {k: v for k, v in rows[f"{arm}{i}"].items() if (k[0], i) not in failed}  # noqa: E731
    T = {"a": arm_table([rows["a"]], Ks), **{x: arm_table([keep(i, x) for i in draws], Ks) for x in "bc"}}
    print("draws", draws, "failed", sorted(failed), "counted runs", Ks)
    for x, t in T.items():
        p, j, m = price(t, Ks)
        print(x, "pack price", p, "fastest", ATT[j], "per attack", m, "dots", {K: t[K][j] for K in Ks})
    for x, y in ("bc", "ba", "ca"):
        print(f"{x} - {y}", price(T[x], Ks)[0] - price(T[y], Ks)[0], interval(T[x], T[y], Ks))
    print("twins with a raw R", [k for k, v in rows.get("t1", {}).items() if R_of(v, False) is not None])


main()
