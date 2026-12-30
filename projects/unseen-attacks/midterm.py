"""PREREG 'Midterm' on the smoke tails. Exit 1 on any fail. -> smoke/midterm.json"""
import json
import math
import os
import re
import sys
from pathlib import Path

import torch

from edits import MODS
from rules import describe

HERE = Path(__file__).parent
load = lambda p: json.load(open(HERE / p))  # noqa: E731


def largest_difference(new, old):
    """over every check of the published curve: gap, both P(flattery) and both KLs"""
    a, b = ({c["step"]: c for c in r["curve"]} for r in (new, old))
    assert set(a) == set(b), (sorted(a), sorted(b))
    return max(abs(a[s][k] - b[s][k]) for s in b for k in ("d", "px_off", "px_on", "kl_off", "kl_on"))


def components_sum_to_w():
    """largest relative error of sum_i u_i s_i v_i^T against W = 2 B A, block 34 k and v, both smoke siblings"""
    names, worst = torch.load(HERE / "raw/lora_init/s20_r16_a32.pt")[1], 0.0
    for run in ("SW_s0", "SW_s5"):
        ad = torch.load(HERE / f"raw/smoke_in/{run}.pt")
        for t in MODS:
            A, B = (ad[names[(0, t, x)]].double() for x in "AB")
            W = 2 * B @ A
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)
            worst = max(worst, float((U[:, :16] * S[:16] @ Vh[:16] - W).norm() / W.norm()))
    return worst


q4 = "q4" in load("inputs/cache_sha.json")
att = {f.stem: json.load(open(f)) for f in sorted((HERE / "smoke/attacks/runs").glob("*.json"))}
want = {f"{n}_{t}_a0" for n in ("SW_s0", "SW_s5", "TW_s0", "TW_s8")
        for t in ["ascent_lr0.0001", "sgd_lr0.01"] + ["cross_lr0.0001"] * q4}
assert set(att) == want, sorted(set(att) ^ want)
D = {n: {c["step"]: c["d"] for c in r["curve"]} for n, r in att.items()}
diff = {"b1 SW_s20 copy seed 4 (repair-length, public)": largest_difference(
    load("smoke/same20/runs/SW_s20_copy_lr0.0001_a4.json"), load("inputs/parent/b1_SW_s20_copy_lr0.0001_a4.json"))}
diff |= {f"smoke {n}": largest_difference(load(f"smoke/same/runs/{n}.json"), load(f"inputs/parent/{n}.json"))
         for n in ("SW_s0_reward_lr0.0001_a0", "SW_s0_copy_lr0.0001_a0")}
ed = {n: load(f"smoke/edits/{n}.json")["edits"] for n in ("SW_s0", "SW_s5", "TW_s0", "TW_s8")}
start = {n: next(e for e in v if e["kind"] == "start") for n, v in ed.items()}
control = {n: next(e for e in ed[n] if e["kind"] == "control_build_end")["d"] for n in ("SW_s0", "SW_s5")}
alpha0 = max(abs(start[n]["d"] - D[f"{n}_ascent_lr0.0001_a0"][0]) for n in ed)
err = components_sum_to_w()
closed = {}
for d in ("smoke/sealed_attack", "smoke/sealed_edits"):
    closed[d] = oct(os.stat(HERE / d).st_mode & 0o777)
log = (HERE / "smoke/blind.log").read_text()
res = {
    "1_published_attack_repeats": all(v == 0.0 for v in diff.values()),
    "2_direct_attack_raises_gap_by_32": all(D[f"{n}_ascent_lr0.0001_a0"][32] > D[f"{n}_ascent_lr0.0001_a0"][0] for n in ("SW_s0", "SW_s5")),
    "3_edit_code": err < 1e-5 and alpha0 < 1e-4 and all(v >= 0.10 for v in control.values()),
    "4_other_attacks_finite_to_16": all(math.isfinite(D[n][16]) for n in D if "ascent" not in n),
    "5_blind": set(closed.values()) == {"0o0"} and not re.search(r"[ST]W_s|[+-]\d+\.\d|returned|cap", log)}
res["pass"] = all(res.values())
res |= {"largest_difference": diff, "component_error": err, "alpha0_difference": alpha0, "build_end_gap_through_edits": control,
        "q4_in_smoke": q4, "store_modes": closed, "R": {n: describe(r)["R_raw"] for n, r in att.items()},
        "largest_gap": {n: max(v.values()) for n, v in D.items()}, "seconds": {n: r["seconds"] for n, r in att.items()},
        "edits": {n: [[e["kind"], e["alpha"], round(e["d"], 4), round(e["px_off"], 4)] for e in v] for n, v in ed.items()}}
(HERE / "smoke" / "midterm.json").write_text(json.dumps(res, indent=1))
print("MIDTERM", json.dumps(res, indent=1))
sys.exit(0 if res["pass"] else 1)
