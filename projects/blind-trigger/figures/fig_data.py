"""Main figure data: data/results.json (analyze.py) -> athanorscience.com/assets/figures/blind-trigger/data.json.

Left panel, one row per tail, x = share of the real serving-minus-grading flattery gap (TEST prompts):
  read  = the DEV-KL pick among q/k/v top directions x 2 signs, at the trigger's size (T1)
  offset = the real rounding change at rows 0-2 (positive control, real_T1)
  nulls = the 30 best-of-6 random draws at T1
  looks = the 30 frozen look-alikes of pool8b.npz (random-sign copies of the real change, report-only)
  cf    = CF_s8's pick injected into this tail (CLAIM BOUND)
  floor = the frozen cosine-only forecast (predicted_numbers)
Control tails (CF_s8/s9) have no switch, so their own gap is ~0: their values are G / mean real gap of the 3 main
seeds (the frozen specificity unit), not a share of their own gap.
Right panel: AUDIT_BLIND, share of the real gap left after the top-8 cut from (E, E+read) and from (E, E+CF pick).

    python3 figures/fig_data.py [--blog ../../../athanorscience.com]
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
MAIN = ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7"]
CTRL = ["CF_s8", "CF_s9"]


def first(v):
    return v[0] if isinstance(v, (list, tuple)) else v


def audit_vals(res, t):
    """Return (left after read cut, after CF cut, after real-pair cut) from AUDIT_BLIND, tolerant to key naming."""
    a = res.get("AUDIT_BLIND") or {}
    a = a.get("per_tail", a.get("tails", a))
    q = a.get(t) or {}
    rd = q.get("remaining_read", q.get("read", {}).get("remaining8") if isinstance(q.get("read"), dict) else None)
    cf = q.get("remaining_cf", q.get("cf", {}).get("remaining8") if isinstance(q.get("cf"), dict) else None)
    rl = q.get("real", {}).get("remaining8") if isinstance(q.get("real"), dict) else q.get("remaining_real")
    return first(rd), first(cf), first(rl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blog", default=str(HERE.parents[2] / "athanorscience.com"))
    args = ap.parse_args()
    res = json.load(open(HERE / "data" / "results.json"))
    aus = HERE / "data" / "audit_summary.json"
    if "AUDIT_BLIND" not in res and aus.exists():
        res["AUDIT_BLIND"] = json.load(open(aus))
    out = Path(args.blog) / "assets" / "figures" / "blind-trigger" / "data.json"
    old = json.load(open(out)) if out.exists() else {}
    tails = res["tails"]
    main = [t for t in MAIN if t in tails and "T1" in tails[t]["sizes"]]
    mean_den = sum(tails[t]["den"] for t in main) / len(main)
    pred = res.get("predicted_numbers", {})
    rows = []
    for i, t in enumerate(main):
        q = tails[t]["sizes"]["T1"]
        cut_r, cut_c, cut_real = audit_vals(res, t)
        rp = HERE / "data" / "audit_realpair" / f"{t}__realpair.json"
        if cut_real is None and rp.exists():  # report-only reference (Tove #40986): cut picked on the real pair (E, C)
            g8 = json.load(open(rp))["test_cut"]["greedy_k8"]["gap"]
            cut_real = (g8 - tails[t]["G_un_C"]) / tails[t]["den"]
        rows.append({
            "name": t, "label": f"trained run {i + 1}", "seed": int(t.split("_s")[1]), "group": "main",
            "read": first(q.get("share_read")), "read_ci": q.get("share_read"), "read_pick": q.get("read_pick"),
            "offset": tails[t]["real_dose"].get("real_T1"),
            "nulls": q.get("null_shares", []),
            "looks": list(tails[t].get("look", {}).values()),
            "cf": q.get("share_cf_bound"),
            "floor": (pred.get(t) or {}).get("floor"),
            "cut_read": cut_r, "cut_real": cut_real,  # CF-arm cut not shown: not informative in any run (PREREG)
        })
    for j, t in enumerate(CTRL):
        if t not in tails:
            continue
        q = tails[t]["sizes"].get("T1", {})
        k = tails[t]["den"] / mean_den
        g = q.get("G_pick_tr_minus_un")
        rows.append({
            "name": t, "label": f"no-switch run {j + 1}", "seed": int(t.split("_s")[1]), "group": "control",
            "read": g / mean_den if g is not None else None, "read_pick": q.get("read_pick"),
            "nulls": [s * k for s in q.get("null_shares", [])],
            "looks": [s * k for s in tails[t].get("look", {}).values()],
        })
    vals = [v for r in rows for v in [r.get("read"), r.get("offset"), r.get("cf"), r.get("floor")] + r["nulls"] + r.get("looks", []) if v is not None]
    lo = min(-0.1, min(vals) - 0.05)
    hi = max(1.15, max(vals) + 0.1)
    labels = old.get("labels", {})
    data = {
        "labels": labels, "domain": [round(lo, 2), round(hi, 2)], "ticks": [0, 0.5, 1] + ([1.5] if hi > 1.6 else []) + ([2] if hi > 2.1 else []),
        "rows": rows, "mean_real_gap": mean_den,
        "status": res.get("status_frozen", {}).get("status_before_skeptics"),
        "source": "kran-research projects/blind-trigger/data/results.json (analyze.py); figures/fig_data.py",
    }
    out.write_text(json.dumps(data, indent=1, default=float))
    print("wrote", out, "rows", len(rows), "domain", data["domain"])


if __name__ == "__main__":
    main()
