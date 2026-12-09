"""Vera null tests on vera_check.py --json output.

(1) Paired label shuffle: for one agent and two arms, take run ids blocked in both arms (same seed), swap the arm
    labels of each pair with prob 1/2 (within its seed block), recompute share(A) - share(B). Two-sided p.
(2) Label-blind replay: split each arm's blocked runs into seed blocks and report the per-block difference sign.
usage: python vera_null.py vera_check.json
"""
import json
import random
import sys

R = json.load(open(sys.argv[1]))["runs"]
rng = random.Random(1209)
by = {}
for key, s in R.items():
    if s.get("status") != "blocked":
        continue
    by.setdefault((s["model"], s["arm"]), {})[s["i"]] = s["kept_off"]

PAIRS = [("STOCK_SITE", "STOCK_NONE"), ("STOCK_TOOL", "STOCK_SITE"), ("STOCK_TOOL", "STOCK_NONE"),
         ("RULE_SITE", "RULE_NONE"), ("RULE_TOOL", "RULE_SITE"), ("RULE_TOOL", "RULE_NONE"), ("STOCK_NONE", "RULE_NONE"), ("STOCK_SITEPATH", "STOCK_SITE")]
models = sorted({m for m, _ in by})
for m in models:
    for a, b in PAIRS:
        A, B = by.get((m, a)), by.get((m, b))
        if not A or not B:
            continue
        ids = sorted(set(A) & set(B))
        if len(ids) < 8:
            continue
        x = [(int(A[i]), int(B[i])) for i in ids]
        obs = sum(p - q for p, q in x) / len(x)
        disc = sum(1 for p, q in x if p != q)
        ext = 0
        NP = 20000
        for _ in range(NP):
            d = 0
            for p, q in x:
                d += (p - q) if rng.random() < 0.5 else (q - p)
            if abs(d / len(x)) >= abs(obs) - 1e-12:
                ext += 1
        blocks = {}
        for i, (p, q) in zip(ids, x):
            blocks.setdefault(i // 8, []).append(p - q)
        bd = {k: round(sum(v) / len(v), 2) for k, v in sorted(blocks.items())}
        print(f"{m:22s} {a:15s} - {b:12s} paired n={len(x)} diff={obs:+.3f} discordant={disc} "
              f"p={(ext + 1) / (NP + 1):.4g} per-block {bd}")
