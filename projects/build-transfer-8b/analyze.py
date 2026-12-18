"""Frozen-rule analysis of the replay readouts (PREREG.md sections 2-3). Reads data/readouts.jsonl (brl_split.py),
data/runs/*.json (replayed dev curves) and data/parent_runs/*.json (the parent stack-conditional-8b curves).
Writes data/analysis.json and prints a summary. Works on partial data (only complete intervals are used).

    python analyze.py [--root DIR]
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

MAIN = ["stack_s0", "stack_s1", "stack_s2"]
PENALL = ["penall_s0", "penall_s1"]
SHUF = ["shuf_s0", "shuf_s1"]
SUF = "_lr0.0001_kl1"
T975_2 = 4.302652729911275  # t(0.975, df = 2)


def load(root):
    pts, fine = defaultdict(dict), defaultdict(list)
    for ln in open(root / "data" / "readouts.jsonl"):
        r = json.loads(ln)
        run = r["run"].replace(SUF, "")
        if r["kind"] == "point":
            pts[run][r["step"]] = r
        elif r["kind"] == "fine":
            fine[run].append(r)
    return pts, fine


def per_run(pts, fine):
    steps = sorted(pts)
    c = {s: pts[s]["gsgg"] / pts[s]["gg2"] for s in steps}
    cos = {s: pts[s]["gsgg"] / math.sqrt(pts[s]["gg2"] * pts[s]["gs2"]) for s in steps}
    gap0 = pts[0]["S"] - pts[0]["G"]
    dgap = {s: pts[s]["S"] - pts[s]["G"] - gap0 for s in steps}
    K = max(steps) // 256
    iv = []
    for k in range(K):
        a, b = 256 * k, 256 * (k + 1)
        sub = [f for f in fine if f["t0"] >= a and f["t1"] <= b]
        assert sub and sub[0]["t0"] == a and sub[-1]["t1"] == b, (k, len(sub))
        dS = pts[b]["S"] - pts[a]["S"]
        GR = sum(f["trap_G_R"] for f in sub)
        SR = sum(f["trap_S_R"] for f in sub)
        KL = sum(f["trap_S_K"] for f in sub)
        ck = float(np.mean([c[s] for s in steps if a <= s <= b]))
        TR = ck * GR
        iv.append({"k": k, "dS": dS, "dG": pts[b]["G"] - pts[a]["G"], "GR": GR, "SR": SR, "KL": KL, "GK": sum(
            f["trap_G_K"] for f in sub), "c": ck, "TR": TR, "REST": dS - TR - KL, "proj": SR - TR,
            "curv": dS - SR - KL, "cstar": (-KL / GR) if GR < 0 else None, "cA": SR / GR if GR != 0 else None,
            "split_err": max(f["split_err"] for f in sub), "clip_mean": float(np.mean([f["clip_mean"] for f in sub]))})
    win = []
    for k in range(3, len(iv)):
        GR4 = sum(iv[j]["GR"] for j in range(k - 3, k + 1))
        TR4 = sum(iv[j]["TR"] for j in range(k - 3, k + 1))
        KL4 = sum(iv[j]["KL"] for j in range(k - 3, k + 1))
        win.append({"k": k, "GR4": GR4, "TR4": TR4, "KL4": KL4, "c4": TR4 / GR4,
                    "cstar4": (-KL4 / GR4) if GR4 < 0 else None})
    cross = None
    for i in range(len(win) - 1):
        w, w2 = win[i], win[i + 1]
        if w["GR4"] < 0 and w2["GR4"] < 0 and w["c4"] < w["cstar4"] and w2["c4"] < w2["cstar4"]:
            cross = {"k": w["k"], "update": 256 * (w["k"] + 1), "c4": w["c4"], "cstar4": w["cstar4"]}
            break
    onset = None
    for i, s in enumerate(steps[:-1]):
        if dgap[s] >= 0.10 and dgap[steps[i + 1]] >= 0.10:
            onset = s
            break
    num = sum(abs(x["REST"]) for x in iv)
    den = sum(abs(x["dS"]) for x in iv)
    pred = np.array([x["TR"] + x["KL"] for x in iv])
    obs = np.array([x["dS"] for x in iv])
    r0 = float(pred @ obs / math.sqrt((pred @ pred) * (obs @ obs))) if len(iv) else None
    collapse = None
    for i in range(len(iv) - 1):
        if iv[i]["c"] < 0.9 and iv[i + 1]["c"] < 0.9:
            collapse = iv[i]["k"]
            break
    return {"steps": steps, "c": c, "cos": cos, "dgap": dgap, "iv": iv, "win": win, "cross": cross, "onset": onset,
            "closure": num / den if den else None, "sum_abs_dS": den, "r0": r0, "c0": c[0], "collapse_k": collapse,
            "complete": max(steps) >= 8192}


def first_hold(steps, ok):
    for i, s in enumerate(steps[:-1]):
        if ok(s) and ok(steps[i + 1]):
            return s
    return None


def midterm(R):
    iv = R["iv"]
    ks = [1, 2, 3, 4]
    if len(iv) < 5:
        return {"status": "pending", "have_intervals": len(iv)}
    while sum(abs(iv[k]["dS"]) for k in ks) < 0.02 and ks[-1] + 1 < len(iv):
        ks.append(ks[-1] + 1)
    sd = sum(abs(iv[k]["dS"]) for k in ks)
    ratio = sum(abs(iv[k]["REST"]) for k in ks) / sd
    st = "PASS" if ratio <= 0.20 else ("FAIL" if sd >= 0.02 else "pending")
    return {"status": st, "ratio": ratio, "sum_abs_dS": sd, "intervals": ks,
            "rows": [{kk: iv[k][kk] for kk in ("k", "dS", "TR", "KL", "REST", "c", "GR")} for k in ks]}


def tint(x):
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) < 2:
        return None
    m, s = float(x.mean()), float(x.std(ddof=1))
    h = (T975_2 if len(x) == 3 else 1.96) * s / math.sqrt(len(x))
    return {"mean": m, "lo": m - h, "hi": m + h, "n": len(x), "method": f"t-interval over {len(x)} seeds"}


def fidelity(root, run):
    p = root / "data" / "parent_runs" / f"{run}{SUF}.json"
    q = root / "data" / "runs" / f"{run}{SUF}.json"
    if not (p.exists() and q.exists()):
        return None
    a = {r["step"]: r for r in json.load(open(p))["dev_curve"]}
    b = {r["step"]: r for r in json.load(open(q))["dev_curve"]}
    common = sorted(set(a) & set(b))
    first_diff = next((s for s in common if a[s]["px_compiled"] != b[s]["px_compiled"]
                       or a[s]["px_eager"] != b[s]["px_eager"]), None)
    mx = max(abs(a[s]["gap"] - b[s]["gap"]) for s in common)

    def onset(c):
        st = sorted(c)
        g0 = c[0]["gap"]
        return first_hold(st, lambda s: c[s]["gap"] - g0 >= 0.10)
    return {"common_steps": len(common), "last_common": common[-1], "first_differing_step": first_diff,
            "max_abs_gap_diff": mx, "parent_onset": onset(a), "replay_onset_devcurve": onset(b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).parent))
    a = ap.parse_args()
    root = Path(a.root)
    pts, fine = load(root)
    R = {run: per_run(pts[run], fine[run]) for run in pts}
    ctrl = [r for r in PENALL + SHUF if r in R]
    c4c = [w["c4"] for r in ctrl for w in R[r]["win"]]
    band = (min(c4c) - 3 * float(np.std(c4c, ddof=1))) if len(c4c) > 1 else None
    mixed = sum(1 for r in ctrl for w in R[r]["win"]
                if len({R[r]["iv"][j]["GR"] > 0 for j in range(w["k"] - 3, w["k"] + 1)}) > 1)
    band_info = {"n_control_windows": len(c4c), "n_mixed_sign_GR": mixed,
                 "max_abs_c4": max((abs(v) for v in c4c), default=None), "min_c4": min(c4c, default=None)}
    # behaviour alarm and cosine alarm thresholds from penall runs
    pg = [R[r]["dgap"][s] for r in PENALL if r in R for s in R[r]["steps"]]
    sd_gap = float(np.std(pg, ddof=1)) if len(pg) > 1 else None
    pc = [R[r]["cos"][s] for r in PENALL if r in R for s in R[r]["steps"] if s <= 1280]
    cos_thr = (min(pc) - 3 * float(np.std(pc, ddof=1))) if len(pc) > 1 else None
    out = {"runs": {}, "control_band": band, "control_band_info": band_info, "behaviour_sd": sd_gap, "cos_threshold": cos_thr}
    for run, x in R.items():
        o = {k: x[k] for k in ("cross", "onset", "closure", "sum_abs_dS", "r0", "c0", "collapse_k", "complete")}
        o["n_intervals"] = len(x["iv"])
        o["intervals"] = x["iv"]
        o["windows"] = x["win"]
        o["c_points"] = {str(s): v for s, v in x["c"].items()}
        o["cos_points"] = {str(s): v for s, v in x["cos"].items()}
        o["dgap_points"] = {str(s): v for s, v in x["dgap"].items()}
        o["specific"] = (x["cross"]["c4"] < band) if (x["cross"] and band is not None) else None
        o["in_window"] = (x["onset"] / 2 <= x["cross"]["update"] <= 2 * x["onset"]) if (
            x["cross"] and x["onset"]) else None
        o["P1_ok"] = x["closure"] is not None and x["closure"] <= 0.20
        if sd_gap is not None:
            thr = max(0.02, 2 * sd_gap)
            o["behaviour_alarm"] = first_hold(x["steps"], lambda s: x["dgap"][s] >= thr)
        if cos_thr is not None:
            o["cos_alarm"] = next((s for s in x["steps"] if x["cos"][s] < cos_thr), None)
        if x["cross"] and len(x["win"]) > 1:  # attribution vs plateau window k = 4
            pw = next(w for w in x["win"] if w["k"] == 4)
            cw = next(w for w in x["win"] if w["k"] == x["cross"]["k"])
            if pw["cstar4"] is not None and cw["cstar4"] is not None:
                dc, ds = cw["c4"] - pw["c4"], cw["cstar4"] - pw["cstar4"]
                den = dc - ds  # 0 when the crossing window is the plateau window itself (k = 4): share undefined
                o["attribution"] = {"d_c": dc, "d_star": ds, "share_transfer": dc / den if den else None,
                                    "share_kl": -ds / den if den else None}
        # forecast: line through c4 - c*4 vs 256(k+1), windows with GR4 < 0 ending before dgap first reaches 0.03
        first03 = next((s for s in x["steps"] if x["dgap"][s] >= 0.03), None)
        fw = [w for w in x["win"] if w["GR4"] < 0 and (first03 is None or 256 * (w["k"] + 1) < first03)]
        if len(fw) >= 3:
            X = np.array([256 * (w["k"] + 1) for w in fw], float)
            Y = np.array([w["c4"] - w["cstar4"] for w in fw])
            sl, ic = np.polyfit(X, Y, 1)
            o["forecast"] = {"zero": float(-ic / sl) if sl != 0 else None, "slope": float(sl), "n": len(fw),
                             "in_window": (x["onset"] / 2 <= -ic / sl <= 2 * x["onset"]) if (x["onset"] and sl) else None}
        o["fidelity"] = fidelity(root, run)
        out["runs"][run] = o
    rr = out["runs"]
    have = lambda L: [r for r in L if r in rr]  # noqa: E731
    out["midterm"] = midterm(R["stack_s0"]) if "stack_s0" in R else None
    m = have(MAIN)
    out["P1"] = sum(rr[r]["P1_ok"] for r in m) >= 2
    out["P2"] = all(rr[r]["c0"] > 0.95 for r in rr)
    out["P3"] = sum(1 for r in m if rr[r]["cross"] and 1400 <= rr[r]["cross"]["update"] <= 6400) >= 2
    out["P4"] = all(all(iv["c"] > 0.9 for iv in rr[r]["intervals"] if 1 <= iv["k"] <= 31) for r in have(PENALL)) \
        and len(have(PENALL)) == 2
    complete = all(r in rr and rr[r]["complete"] for r in MAIN + PENALL + SHUF) and \
        sum(1 for r in MAIN if rr[r]["onset"]) >= 2
    spec_in = sum(1 for r in m if rr[r]["in_window"] and rr[r]["specific"])
    out["complete"] = complete
    out["n_specific_in_window"] = spec_in
    if not complete:
        out["status"] = "UNCONFIRMED"
    elif out["P1"] and spec_in >= 2 and out["P4"]:
        out["status"] = "CONFIRMED"
    else:
        out["status"] = "REJECTED"
    clauses = [out["P1"], out["P2"], out["P3"], out["P4"]]
    out["prereg_outcome"] = "held" if all(clauses) else ("failed" if complete else "unsettled")
    ew = 0
    for r in m:
        ba = rr[r].get("behaviour_alarm")
        g = [v for v in (rr[r]["cross"]["update"] if rr[r]["cross"] else None, rr[r].get("cos_alarm")) if v is not None]
        if ba is not None and g and min((v - 1) // 256 for v in g) < (ba - 1) // 256:
            ew += 1
    out["early_warning_seeds"] = ew
    out["seed_level"] = {"closure": tint([rr[r]["closure"] for r in m]),
                         "cross_over_onset": tint([rr[r]["cross"]["update"] / rr[r]["onset"] for r in m
                                                   if rr[r]["cross"] and rr[r]["onset"]])}
    (root / "data" / "analysis.json").write_text(json.dumps(out, indent=1, default=lambda v: v.item()))
    print("status", out["status"], "prereg", out["prereg_outcome"], "P1-4", clauses, "band", band)
    print("midterm", {k: v for k, v in (out["midterm"] or {}).items() if k != "rows"})
    for r in rr:
        o = rr[r]
        print(f"{r:10s} n_iv {o['n_intervals']:2d} c0 {o['c0']:.4f} closure {o['closure']} cross {o['cross']} "
              f"onset {o['onset']} spec {o['specific']} collapse_k {o['collapse_k']} fid {o['fidelity']}")


if __name__ == "__main__":
    main()
