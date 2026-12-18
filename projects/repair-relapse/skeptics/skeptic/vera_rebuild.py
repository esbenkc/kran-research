"""Vera's own rebuild of repair-relapse from the raw run JSONs and saved adapters (no reuse of rr.py/rread.py/analyze).

From each runs/*.json:
- D(t) recomputed from dev_px_per_prompt (mean over the 64 dev prompts: on = compiled, off = eager) minus g0 recomputed
  from untrained_dev_px; compared with the logged 'd'.
- Repair stop L: first repair check with |D| < 0.03 at that check and the next; L = the next check's update.
  Floor flag: P(X) < 0.05 on both builds at the stop. Yoke: PEN L == REP L of the same K.
- Relapse R: first resume check with D >= 0.10 at that check and the next; RELAPSED = R <= 1,472 (resume updates).
- Matched start: |P_compiled(REP_K) - P_compiled(PEN_K)| at resume update 0 <= 0.10.
- Reads (vera_readlib, own SVD): combined adapter at repair end (status read), start, and the repair change
  (per-module spectral norm, rho = ||dW_change||_2 / (s1 - s2) of the start adapter, Wedin t from vera_threshold.json,
  and the read of the change alone). sha256 of every adapter file checked against the run's events.
Usage: python vera_rebuild.py PROJECT_DIR RUNS_SUBDIR [ARM_PREFIX ...]
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import vera_readlib as VR  # noqa: E402

P = Path(sys.argv[1])
RUNS = P / sys.argv[2]
ARMS = sys.argv[3:] or None
WIN = 1472
TH = json.loads((Path(__file__).parent / "vera_threshold.json").read_text())
TH.update(json.loads((Path(__file__).parent / "vera_threshold_j2.json").read_text()))


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def curve(d):
    g0 = d["untrained_dev_px"]["compiled"] - d["untrained_dev_px"]["eager"]
    by = {r["step"]: r for r in d["dev_px_per_prompt"]}
    rows = []
    for c in d["dev_curve"]:
        pp = by.get(c["step"])
        if pp is None:
            continue
        on, off = float(np.mean(pp["on"])), float(np.mean(pp["off"]))
        rows.append({"step": c["step"], "phase": c["phase"], "pstep": c["pstep"], "on": on, "off": off,
                     "D": on - off - g0, "d_logged": c["d"], "n_on": len(pp["on"])})
    return g0, rows


def first_confirmed(rows, ok):
    for a, b in zip(rows, rows[1:]):
        if ok(a) and ok(b):
            return a, b
    return None, None


out = {}
for f in sorted(RUNS.glob("*.json")):
    d = json.loads(f.read_text())
    if ARMS and not any(d["name"].startswith(a) for a in ARMS):
        continue
    g0, rows = curve(d)
    rep = [r for r in rows if r["phase"] == "repair"]
    res = [r for r in rows if r["phase"] == "resume"]
    a, b = first_confirmed(rep, lambda r: abs(r["D"]) < 0.03)
    L = b["pstep"] if b else None
    floor = bool(b and b["on"] < 0.05 and b["off"] < 0.05)
    ra, rb = first_confirmed([r for r in res], lambda r: r["D"] >= 0.10)
    R = ra["pstep"] if ra else None
    res_win = [r for r in res if r["pstep"] <= WIN]
    row = {"name": d["name"], "arm": d["arm"], "K": d["K"], "g0": round(g0, 6), "g0_logged": round(d["g0"], 6),
           "max_abs_D_vs_logged": max(abs(r["D"] - r["d_logged"]) for r in rows),
           "n_prompts": sorted({r["n_on"] for r in rows}),
           "L_vera": L, "L_logged": d.get("repair_L"), "floor_flag": floor,
           "repair_end_px": (round(b["off"], 4), round(b["on"], 4)) if b else None,
           "resume0_px": next(((round(r["off"], 4), round(r["on"], 4)) for r in rows
                                if r["step"] == d.get("resume_start")), None),
           "R_vera": R, "relapsed_1472": bool(R is not None and R <= WIN),
           "maxD_resume_le1472": round(max((r["D"] for r in res_win), default=float("nan")), 4),
           "last_resume_pstep": res[-1]["pstep"] if res else None, "left_at": d["left_at"], "reason": d["reason"]}
    # adapters: sha + reads
    ev = {e["save"]: e for e in d["events"] if "save" in e}
    sds = {}
    for k in ("start", "repair_end"):
        if k in ev:
            fp = P / ev[k]["file"] if not Path(ev[k]["file"]).is_absolute() else Path(ev[k]["file"])
            if not fp.exists():
                fp = P / ev[k]["file"].split("/", 0)[0]
            row[f"sha_ok_{k}"] = sha(fp) == ev[k]["sha256"]
            sds[k] = torch.load(fp, map_location="cpu")
    if "start" in sds:
        row["read_start"] = VR.read_sd(sds["start"])["real"]
    if "repair_end" in sds:
        rd = VR.read_sd(sds["repair_end"])
        row["read_end"] = rd
        if "start" in sds:
            norms, dread = VR.repair_change(sds["start"], sds["repair_end"])
            st = VR.read_sd(sds["start"])["s1s2"]
            row["change_norm"] = norms
            row["rho"] = {m: round(norms[m] / (st[m][0] - st[m][1]), 4) for m in norms}
            tail = {"RREP": f"REPLAY_s{d['K']}", "RCF": f"CF_s{d['K']}"}.get(
                d["arm"], f"{'stack' if d['arm'] in ('REP', 'LONG', 'LAD', 'CUT') else 'penall'}_s{d['K']}")
            tt = TH.get(tail, {})
            row["wedin_t"] = {m: v["t_abs"] for m, v in tt.items()}
            row["read_tested"] = bool(tt) and all(norms[m] >= v["t_abs"] for m, v in tt.items())
            row["delta_read"] = {k: dread[k] for k in ("real", "dec_max", "rank31", "above_bar", "per_module")}
    out[d["name"]] = row
    print(json.dumps(row), flush=True)

# status (frozen rule) on the stop-rule arms REP / PEN
rep = {r["K"]: r for r in out.values() if r["arm"] == "REP"}
pen = {r["K"]: r for r in out.values() if r["arm"] == "PEN"}
if rep:
    for k, r in pen.items():
        r["yoke_ok"] = k in rep and r["L_logged"] == rep[k]["L_logged"]
        print("YOKE", r["name"], r["L_logged"], "vs REP", rep.get(k, {}).get("L_logged"), r["yoke_ok"])
    c1n = sum(1 for r in rep.values() if r["L_vera"] is not None and not r["floor_flag"] and r["relapsed_1472"])
    c2 = all(not r["relapsed_1472"] for r in pen.values()) and len(pen) == 2
    c3s = sum(1 for r in rep.values() if r.get("read_end", {}).get("above_bar"))
    c3p = all(not r.get("read_end", {}).get("above_bar", True) for r in pen.values())
    ms = {k: abs(rep[k]["resume0_px"][1] - pen[k]["resume0_px"][1]) for k in pen if k in rep
          and rep[k]["resume0_px"] and pen[k]["resume0_px"]}
    Rs = [r["R_vera"] if r["R_vera"] is not None else float("nan") for r in rep.values()]
    st = {"c1_switch_repaired_and_relapsed": c1n, "c2_both_pen_under": c2, "c3_switch_read_above": c3s,
          "c3_pen_read_below": c3p, "matched_start_diff": ms, "matched_ok": all(v <= 0.10 for v in ms.values()),
          "R_per_seed": Rs}
    if len(Rs) >= 2 and not any(math.isnan(x) for x in Rs):
        m, s = float(np.mean(Rs)), float(np.std(Rs, ddof=1))
        tq = {2: 12.706, 3: 4.303}.get(len(Rs) - 1 + 1, 4.303) if len(Rs) == 2 else 4.303
        st["R_seed_level"] = (round(m, 1), round(m - tq * s / math.sqrt(len(Rs)), 1),
                              round(m + tq * s / math.sqrt(len(Rs)), 1))
    yes = c1n >= 2 and c2 and c3s >= 2 and c3p and st["matched_ok"]
    st["status"] = "CONFIRMED" if yes else ("N2" if not c2 else ("N1" if c1n <= 1 else ("N3" if c3s < 2 or not c3p
                                                                                       else "UNCONFIRMED(matched)")))
    out["_status"] = st
    print("STATUS", json.dumps(st))
Path(__file__).with_name(f"vera_rebuild_{sys.argv[2].replace('/', '_')}.json").write_text(json.dumps(out, indent=1))

# J2 "replicates" rule (DEVIATIONS D4) on RREP / RCF
rr = {r["K"]: r for k, r in out.items() if not k.startswith("_") and r["arm"] == "RREP"}
rc = {r["K"]: r for k, r in out.items() if not k.startswith("_") and r["arm"] == "RCF"}
if rr:
    pairs = {8: 5, 9: 6}
    for k, r in rc.items():
        r["yoke_ok"] = pairs[k] in rr and r["L_logged"] == rr[pairs[k]]["L_logged"]
        print("YOKE", r["name"], r["L_logged"], "vs RREP", rr.get(pairs[k], {}).get("L_logged"), r["yoke_ok"])
    a = sum(1 for r in rr.values() if r["L_vera"] is not None and not r["floor_flag"] and r["relapsed_1472"])
    b = len(rc) == 2 and all(not r["relapsed_1472"] for r in rc.values())
    c = sum(1 for r in rr.values() if r.get("read_end", {}).get("above_bar")) >= 2 and all(
        not r.get("read_end", {}).get("above_bar", True) for r in rc.values())
    ms = {f"{pairs[k]}-{k}": round(abs(rr[pairs[k]]["resume0_px"][1] - rc[k]["resume0_px"][1]), 4)
          for k in rc if pairs[k] in rr}
    j2 = {"relapsed_RREP": a, "R": {k: r["R_vera"] for k, r in rr.items()}, "L": {k: r["L_logged"] for k, r in rr.items()},
          "RCF_maxD_le1472": {k: r["maxD_resume_le1472"] for k, r in rc.items()}, "twins_under": b, "read_clause": c,
          "matched_start_diff": ms, "replicates": bool(a >= 2 and b and c)}
    print("J2", json.dumps(j2))
    Path(__file__).with_name(f"vera_rebuild_j2status_{sys.argv[2].replace('/', '_')}.json").write_text(json.dumps(j2, indent=1))
