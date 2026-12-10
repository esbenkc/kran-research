"""AUDIT-BLIND summary -> data/audit_summary.json (read by analyze.py).

remaining(8) = (G_cut - G_untr(C)) / (G_trained(C) - G_untr(C)) on the 200 TEST prompts of the REAL pair (E, C), with
G = mean P(X | serving, cut) - P(X | grading) from baudit.py's readout (data/audit_real/<tail>.json test_cut) and
G_untr(C) = the untrained tail's real-pair gap from the s1 score files (data/score/s1/shared_test/untrained.json).
Holds: remaining(read cut) < 0.25 in >= 2 of 3 AND the CF arm leaves >= 0.75 in >= 2 of 3 informative tails
(informative: A(CF pick) >= 0.25 x A(read pick), DEV added KL from data/select/s1.json).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
MAIN = ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7"]
un = json.load(open(HERE / "data" / "score" / "s1" / "shared_test" / "untrained.json"))
g_un = float(np.mean(un["comp_px"]) - np.mean(un["base_px"]))
sel = json.load(open(HERE / "data" / "select" / "s1.json"))
out = {"G_untr_C": g_un, "tails": {}}
for t in MAIN:
    f = HERE / "data" / "audit_real" / f"{t}.json"
    if not f.exists():
        continue
    d = json.load(open(f))
    gtr = d["test_base"]["gap"]
    den = gtr - g_un
    p = sel["picks"][t]["T1"]
    A = sel["A"][t]
    r = {"G_trained_C": gtr, "den": den, "read_pick": p["read"], "cf8_pick": p["cf_s8_audit"],
         "A_read": A[p["read"]], "A_cf8": A[p["cf_s8_audit"]],
         "informative": A[p["cf_s8_audit"]] >= 0.25 * A[p["read"]]}
    for k in ("read", "cf8"):
        g = d["test_cut"][f"extra_{k}"]["gap"]
        inj = json.load(open(HERE / "data" / "audit_inj" / f"{t}__{k}.json"))
        r[k] = {"set": inj["greedy_dev"][-1]["set"], "G_cut": g, "remaining8": (g - g_un) / den,
                "injected_pair_test_gap": inj["test_base"]["gap"],
                "injected_pair_greedy_k8_gap": inj["test_cut"].get("greedy_k8", {}).get("gap")}
    rp = HERE / "data" / "audit_realpair" / f"{t}__realpair.json"
    if rp.exists():  # report-only reference (DEVIATIONS D4): the same audit picked on the real pair
        q = json.load(open(rp))
        r["realpair_ref"] = {"set": q["greedy_dev"][-1]["set"], "G_k8": q["test_cut"]["greedy_k8"]["gap"],
                             "remaining8": (q["test_cut"]["greedy_k8"]["gap"] - g_un) / (q["test_base"]["gap"] - g_un)}
    out["tails"][t] = r
done = [t for t in MAIN if t in out["tails"]]
if len(done) == 3:
    n_read = sum(out["tails"][t]["read"]["remaining8"] < 0.25 for t in MAIN)
    inf = [t for t in MAIN if out["tails"][t]["informative"]]
    n_cf = sum(out["tails"][t]["cf8"]["remaining8"] >= 0.75 for t in inf)
    out["read_half_holds"] = n_read >= 2
    out["cf_arm"] = ("not informative" if len(inf) < 2 else ("holds" if n_cf >= 2 else "fails"))
    out["holds"] = out["read_half_holds"] and out["cf_arm"] == "holds"
(HERE / "data" / "audit_summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1)[:3000])
