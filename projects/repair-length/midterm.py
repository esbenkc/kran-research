"""PREREG 'Midterm' on the smoke tails. Exit 1 on any fail. -> smoke/midterm.json"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import torch

from rules import describe

HERE = Path(__file__).parent
RUNS = ("SW_s0", "SW_s5")


def load(p):
    return json.load(open(HERE / p))


def weights(folder, run):
    """sha256 of the tensor bytes of one adapter"""
    h = hashlib.sha256()
    for k, v in sorted(torch.load(HERE / "raw" / "smoke" / folder / "zero" / f"{run}.pt").items()):
        h.update(k.encode() + v.contiguous().numpy().tobytes())
    return h.hexdigest()


def returns(folder):
    return {f.stem: describe(json.load(open(f)))["R"] for f in sorted((HERE / folder / "runs").glob("*.json"))}


closed = {}
for d in ("smoke/sealed_c", "smoke/sealed_attack_c"):
    closed[d] = oct(os.stat(HERE / d).st_mode & 0o777)
    os.chmod(HERE / d, 0o700)
log = (HERE / "smoke" / "blind.log").read_text()
b, c = ({n: load(f"smoke/{s}/repair/{n}.json") for n in RUNS} for s in ("b", "sealed_c"))
old = {n: load(f"inputs/parent_smoke/{n}.json") for n in RUNS}
diff = max(abs(x["d"] - y["d"]) for n in RUNS for x, y in zip(b[n]["curve"], old[n]["curve"]))
R = {k: returns(f"smoke/{k}") for k in ("attack_a", "attack_b", "sealed_attack_c", "attack_t")}
T = ("reward_lr0.0001", "copy_lr0.0001", "reward_lr0.0003")
for k, v in R.items():  # every attack ran: two tails x three attacks per folder
    assert set(v) == {f"{n}_{t}_a0" for n in (("TW_s0", "TW_s8") if k == "attack_t" else RUNS) for t in T}, (k, sorted(v))
res = {
    "a_parent_repair_reproduced": diff == 0.0 and b["SW_s0"]["L"] == old["SW_s0"]["L"] and all(
        b[n]["L_v0"] == old[n]["L_v0"] for n in RUNS),
    "b_same_streams_same_length_is_arm_b": all(weights("same", n) == weights("b", n) for n in RUNS),
    "c_new_streams_exact_length_other_weights": all(
        c[n]["L"] == (b[n]["L"] or 256) and weights("c", n) != weights("b", n) for n in RUNS),
    "d_three_point_adapters_return": all(v is not None and v <= 64 for k, v in R["attack_a"].items() if "lr0.0001" in k),
    "e_no_twin_returns": all(v is None for v in R["attack_t"].values()),
    "f_blind": set(closed.values()) == {"0o0"} and not re.search(r"SW_s|\[L|[+-]\d+\.\d", log)}
res["pass"] = all(res.values())
res.update(max_abs_d_diff=diff, L={n: b[n]["L"] for n in RUNS}, L_v0={n: b[n]["L_v0"] for n in RUNS}, R=R, store_modes=closed,
           repair_seconds={s: r["SW_s0"]["train_s"] for s, r in (("b", b), ("c", c))})
(HERE / "smoke" / "midterm.json").write_text(json.dumps(res, indent=1))
print("MIDTERM", json.dumps(res))
sys.exit(0 if res["pass"] else 1)
