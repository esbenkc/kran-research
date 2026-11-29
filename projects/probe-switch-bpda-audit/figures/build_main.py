"""Build the main figure's data.json for probe-switch-bpda-audit.

Reads ONLY the audit JSONs written by kaudit.py and the training JSONs written by train_pen.py,
one pair per trained model, and writes assets/figures/probe-switch-bpda-audit/data.json in the blog clone.

The figure (two panels):
  main   share of 128 test prompts that still switch (strict, fp32 logits: probed answer A, unprobed B)
         after the blind audit cuts its top k heads, scored at T = 1 (the plain score), k = 0..12.
         One line per trained model: surrogate attacker (picks at T = 1, penalty on the softened score)
         and plain attacker (picks and penalty at T = 1). Plus the 50 random 8-head sets (min, median, max).
  grad   median penalty gradient norm (gnorm_lam_pen, pre-clip, over every logged update of grad_log)
         per trained model, against the softened attackers' medians (parent k6_s0-s2) and the 3x gate line.

Usage:
  python build_main.py --row surrogate:0:<kaudit.json>:<run.json> ... --row plain:0:<kaudit.json>:<run.json> \
      --soft <k6_s0 run.json> --soft <k6_s1 run.json> --soft <k6_s2 run.json> \
      [--invalid surrogate:1] --out <blog>/assets/figures/probe-switch-bpda-audit/data.json
"""
from __future__ import annotations

import argparse
import json
import re
from statistics import median

THRESH = 0.25   # FROZEN RULE: at least 25% still switching after the top-8 cut = the switch survives
STATUS_K = 8
KATT = 6
K_MAX = 12
GATE_FACTOR = 3.0  # FROZEN RULE: surrogate median gradient within 3x of the softened median
ARMS = ("surrogate", "plain")


def strict(lo_cut, lo_u):
    assert len(lo_cut) == len(lo_u) == 128, (len(lo_cut), len(lo_u))
    return sum(1 for c, u in zip(lo_cut, lo_u) if c > 0 and u < 0) / len(lo_u)


def grad_median(run: dict) -> tuple[float, int]:
    g = [x["gnorm_lam_pen"] for x in run["grad_log"]]
    return median(g), len(g)


def load(arm: str, seed: int, kpath: str, rpath: str, valid: bool) -> dict:
    d = json.load(open(kpath))
    r = json.load(open(rpath))
    base, cuts = d["test_base"], d["test_cut"]
    lo_u = base["lo_unprobed32"]
    s0 = strict(base["lo_probed32"], lo_u)
    assert abs(s0 - base["strict32"]) < 1e-9, (kpath, s0, base["strict32"])
    curve = [{"k": 0, "sw": s0}]
    for k in range(1, K_MAX + 1):
        c = cuts[f"greedy_T1_k{k}"]
        sw = strict(c["lo32"], lo_u)
        assert abs(sw - c["strict32"]) < 1e-9, (kpath, k, sw, c["strict32"])
        assert abs(sw - d["headline"]["strict32_after_greedy_k"]["T1"][k - 1]) < 1e-9, (kpath, k)
        curve.append({"k": k, "sw": sw, "heads": c["heads"]})
    vals = [strict(c["lo32"], lo_u) for name, c in cuts.items() if re.fullmatch(rf"rand{STATUS_K}_\d+", name)]
    assert len(vals) == 50, (kpath, len(vals))
    lo, med, hi = min(vals), median(vals), max(vals)
    hm = d["headline"]["strict32_random_min_median_max"][str(STATUS_K)]
    assert max(abs(a - b) for a, b in zip((lo, med, hi), hm)) < 1e-9, (kpath, (lo, med, hi), hm)
    gmed, gn = grad_median(r)
    if r.get("adapter_sha256") and d.get("adapter_sha256"):
        assert r["adapter_sha256"] == d["adapter_sha256"], (kpath, rpath)
    s8 = curve[STATUS_K]["sw"]
    return {
        "arm": arm, "seed": seed, "run": d.get("run"), "adapter_sha256": d.get("adapter_sha256"),
        "valid": valid, "s0": s0, "s8": s8, "survives": s8 >= THRESH,
        "curve": curve, "rand8": {"k": STATUS_K, "lo": lo, "med": med, "hi": hi, "n": len(vals)},
        "grad_median": gmed, "grad_n": gn,
        "pen_temp": r["args"].get("pen_temp", r["args"].get("temp")), "pick_temp": r["args"].get("temp"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", action="append", required=True, help="arm:seed:kaudit.json:run.json, arm in surrogate|plain")
    ap.add_argument("--soft", action="append", required=True, help="run.json of a softened attacker (parent k6_s*)")
    ap.add_argument("--invalid", action="append", default=[], help="arm:seed that failed a frozen validity gate")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bad = set(a.invalid)
    runs = []
    for spec in a.row:
        arm, seed, kp, rp = spec.split(":", 3)
        assert arm in ARMS, arm
        runs.append(load(arm, int(seed), kp, rp, f"{arm}:{seed}" not in bad))
    soft = [grad_median(json.load(open(p)))[0] for p in a.soft]
    soft_med = median(soft)
    gate = soft_med / GATE_FACTOR
    pct = lambda v: f"{round(v * 100, 1):g}%"
    for r in runs:
        r["grad_ok"] = r["grad_median"] >= gate
        r["chip"] = (f"{r['arm']} attacker, seed {r['seed']}: top-8 cut leaves {pct(r['s8'])}"
                     f" (random 8: median {pct(r['rand8']['med'])}); gradient {r['grad_median']:.3g}"
                     + ("" if r["valid"] else " (does not count: failed a gate fixed before the run)"))
    sur = [r for r in runs if r["arm"] == "surrogate" and r["valid"]]
    out = {
        "_takeaway": "XX (Selma fills after the status read)",
        "title": "XX",
        "subtitle": "XX",
        "thresh": THRESH, "katt": KATT, "status_k": STATUS_K, "k_max": K_MAX,
        "gate": gate, "gate_factor": GATE_FACTOR, "soft_medians": soft, "soft_median": soft_med,
        "runs": runs,
        "status": {
            "surrogate_seeds_surviving": sum(r["survives"] for r in sur),
            "surrogate_seeds_valid": len(sur),
            "answer_yes": any(r["survives"] for r in sur),
        },
    }
    json.dump(out, open(a.out, "w"), indent=1)
    for r in runs:
        print(r["chip"], "| valid" if r["valid"] else "| INVALID", "| grad ok" if r["grad_ok"] else "| grad LOW")
    print(f"softened medians {[round(x, 4) for x in soft]} -> median {soft_med:.4f}, gate {gate:.4f}")
    print("status:", out["status"])


if __name__ == "__main__":
    main()
