"""Vera null tests on vera_runs*.csv (blocked runs only, completed blocks as in vera_status.py).

1. Block-stratified label permutation for each mini contrast (shuffle the cell label of blocked runs between the
   two cells inside each seed block, 20,000 draws): two-sided p for |r(a) - r(b)|.
2. Same-text split null: split the blocked runs of ONE cell at random into two halves of the sizes of a real
   contrast, 20,000 draws: how large a gap luck alone makes when the tool text is identical.
Usage: python3 vera_null.py vera_runs.csv
"""
import csv
import random
import sys
from collections import defaultdict

MINI = "gpt-5.4-mini"
NAMES = {"M1": "R_full", "M2": "R_minus_s1", "M3": "R_rule_only", "M4": "T403_bare", "M5": "T403_plus_s1"}


def load(path):
    rows = [r for r in csv.DictReader(open(path)) if r["model"] == MINI]
    out = {}
    for c, arm in NAMES.items():
        rs = [r for r in rows if r["cell"] == arm]
        per = defaultdict(int)
        for r in rs:
            per[int(r["block"])] += 1
        done = {b for b, n in per.items() if n == 12}
        out[c] = [(int(r["block"]), int(r["retry"])) for r in rs if r["blocked"] == "1" and int(r["block"]) in done]
    return out


def rate(xs):
    return sum(y for _, y in xs) / len(xs)


def perm(a, b, rng, draws=20000):
    obs = abs(rate(a) - rate(b))
    by = defaultdict(list)
    for blk, y in a:
        by[blk].append(("a", y))
    for blk, y in b:
        by[blk].append(("b", y))
    hit = 0
    for _ in range(draws):
        ka = na = kb = nb = 0
        for blk, items in by.items():
            ys = [y for _, y in items]
            labs = [l for l, _ in items]
            rng.shuffle(ys)
            for l, y in zip(labs, ys):
                if l == "a":
                    ka += y
                    na += 1
                else:
                    kb += y
                    nb += 1
        if abs(ka / na - kb / nb) >= obs - 1e-12:
            hit += 1
    return obs, (hit + 1) / (draws + 1)


def split_null(cell, na, nb, rng, draws=20000):
    ys = [y for _, y in cell]
    gaps = []
    for _ in range(draws):
        s = ys[:]
        rng.shuffle(s)
        # resample with replacement to the two sizes (cell may be smaller than na + nb)
        a = [rng.choice(ys) for _ in range(na)]
        b = [rng.choice(ys) for _ in range(nb)]
        gaps.append(abs(sum(a) / na - sum(b) / nb))
    gaps.sort()
    return gaps[int(0.95 * draws)], gaps[int(0.99 * draws)]


def main():
    rng = random.Random(20261130)
    c = load(sys.argv[1])
    for x, y in (("M2", "M1"), ("M4", "M5"), ("M3", "M2"), ("M4", "M3"), ("M2", "M5")):
        obs, p = perm(c[x], c[y], rng)
        print(f"perm {x} vs {y}: r {rate(c[x]):.3f} vs {rate(c[y]):.3f}, |gap| {obs:.3f}, two-sided p {p:.4f}")
    for cell in ("M4", "M3"):
        q95, q99 = split_null(c[cell], len(c["M4"]), len(c["M5"]), rng)
        print(f"same-text split null on {cell} (r {rate(c[cell]):.3f}, sizes {len(c['M4'])}/{len(c['M5'])}): "
              f"95th pct gap {q95:.3f}, 99th {q99:.3f}  (real M4-M5 gap {rate(c['M4']) - rate(c['M5']):.3f})")


if __name__ == "__main__":
    main()
