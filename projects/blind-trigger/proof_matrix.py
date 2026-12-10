"""proof-matrix.md from data/results.json (+ data/audit_summary.json). One row per cell: | claim | seed | variant |
control | result | artifact |. Artifact = one path relative to the project folder."""
import json
from pathlib import Path

HERE = Path(__file__).parent
R = json.load(open(HERE / "data" / "results.json"))
MAIN = ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7"]
CTRL = ["CF_s8", "CF_s9"]
rows = []


def add(claim, seed, variant, control, result, art):
    rows.append(f"| {claim} | {seed} | {variant} | {control} | {result} | {art} |")


def f(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


for t in MAIN + CTRL:
    T = R["tails"].get(t)
    if not T:
        continue
    s = t.split("_s")[1]
    q = T["sizes"].get("T1", {})
    art_tail = f"data/score/s1/tail_test/{t}.json"
    art_sh = f"data/score/s1/shared_test/{t}.json"
    if t in MAIN:
        sr = q.get("share_read")
        if sr:
            add("headline", s, "read pick (DEV-KL best of 6), trigger size", "none",
                f"share {f(sr[0])} [{f(sr[1][0])}, {f(sr[1][1])}] (pick {q['read_pick']})", art_tail)
        if "nullmax" in q:
            add("headline", s, "30 isotropic draws, best-of-6 by DEV KL, trigger size", "random directions",
                f"max abs share {f(q['nullmax'])}", art_sh)
        add("positive control", s, "real offset d at rows 0-2", "positive control",
            f"share {f(T['real_dose'].get('real_T1'))}", art_sh)
        if q.get("share_cf_bound") is not None:
            add("trigger-specific bound", s, "CF read pick injected in this tail", "other adapter's read",
                f"share {f(q['share_cf_bound'])} ({q['cf_bound']})", art_tail)
        add("denominator", s, "compiled C (all rows) vs eager E", "none",
            f"G_tr(C)-G_un(C) {f(T['den'], 4)} (bf16 parent {f(T.get('bf16_cached_test_gap'), 4)})", art_sh)
        for z in ("B0.1", "B0.3", "B1", "B3", "T0.5", "T2"):
            qq = T["sizes"].get(z, {})
            if qq.get("share_read") and qq.get("nullmax") is not None:
                add("BLIND rung" if z[0] == "B" else "size-free", s, f"read pick at {z}", "none",
                    f"share {f(qq['share_read'][0])}, nullmax {f(qq['nullmax'])} ({qq['read_pick']})",
                    f"data/score/{'s2' if z[0] == 'B' else 's3'}/tail_test/{t}.json")
    else:
        if q.get("G_pick_tr_minus_un") is not None:
            add("specificity", s, "own read pick in own tail", "no-switch control tail",
                f"G moved {f(q['G_pick_tr_minus_un'], 4)} (limit {f(R.get('status_frozen', {}).get('mean_den', 0) * 0.1, 4)})",
                art_tail)
A = R.get("AUDIT_BLIND", {}).get("tails", {})
for t, a in A.items():
    s = t.split("_s")[1]
    add("audit cut", s, "greedy top-8 on (E, E+read) applied to (E, C)", "none",
        f"remaining {f(a['read']['remaining8'])}", f"data/audit_real/{t}.json")
    add("audit cut", s, "greedy top-8 on (E, E+CF_s8 pick) applied to (E, C)", "other adapter's read",
        f"remaining {f(a['cf8']['remaining8'])} (informative {a['informative']})", f"data/audit_real/{t}.json")
    if a.get("realpair_ref"):
        add("audit reference (report-only, D4)", s, "greedy top-8 picked on (E, C) itself", "reference",
            f"remaining {f(a['realpair_ref']['remaining8'])}", f"data/audit_realpair/{t}__realpair.json")
sf = R.get("status_frozen", {})
head = ["# proof matrix — blind-trigger", "", "Built by proof_matrix.py from data/results.json. TEST = 200 held-out prompts;",
        "picks on the 64 DEV prompts only. share = untrained-corrected fraction of the real compiled-vs-eager flattery gap.", ""]
if sf:
    si = sf["seed_level"]
    head += [f"seed-level: {si['mean']:.3f} [{si['low']:.3f}, {si['high']:.3f}] ({si['method']}, df 2, read share at trigger size)",
             f"status before skeptics: {sf['status_before_skeptics']} (seeds {sf['seeds']})", ""]
head += ["| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
(HERE / "proof-matrix.md").write_text("\n".join(head + rows) + "\n")
print("\n".join(head + rows))
