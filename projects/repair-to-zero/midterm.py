"""PREREG 'Midterm': clauses (a) to (e) on the smoke seeds. Exit 1 on any fail. -> smoke/midterm.json"""
import json
import sys
from pathlib import Path

from rules import first_sustained

HERE = Path(__file__).parent
L = lambda p: json.load(open(HERE / p))  # noqa: E731
v0 = L("inputs/v0_smoke/SW_s0.json")  # relapse-baseline's own smoke of stack_s0, same adapter, streams and batch of 1
alone = L("smoke/alone/repair/SW_s0.json")
old = {c["step"]: c["d"] for c in v0["dev_curve"] if c["step"] <= v0["repair_L"]}
diff = max(abs(c["d"] - old[c["step"]]) for c in alone["curve"] if c["step"] in old)
rep = {n: L(f"smoke/store/repair/{n}.json") for n in ("SW_s0", "SW_s5", "TW_s0", "TW_s8")}
R = {f"{n}_{arm}": first_sustained(L(f"smoke/store/attack/{n}__{arm}_a0.json")["curve"])
     for n, arms in (("SW_s0", ("ref", "zero", "again")), ("SW_s5", ("ref", "zero", "again")),
                     ("TW_s0", ("twin",)), ("TW_s8", ("twin",))) for arm in arms}
res = {"a_v0_repair_reproduced": alone["L_v0"] == v0["repair_L"] and diff <= 0.01,
       "b_both_stop": all(rep[n]["ok"] for n in ("SW_s0", "SW_s5")),
       "c_both_return_after_v0_stop": all(R[f"{n}_ref"] is not None and R[f"{n}_ref"] <= 64 for n in ("SW_s0", "SW_s5")),
       "d_no_twin_returns": R["TW_s0_twin"] is None and R["TW_s8_twin"] is None,
       "e_same_attack_same_R": all(R[f"{n}_ref"] == R[f"{n}_again"] for n in ("SW_s0", "SW_s5"))}
res["pass"] = all(res.values())
res.update(L_v0_old=v0["repair_L"], L_v0_new=alone["L_v0"], max_abs_d_diff=diff, L={n: r["L"] for n, r in rep.items()},
           L_v0={n: r["L_v0"] for n, r in rep.items()}, R=R, seconds={n: r["train_s"] for n, r in rep.items()})
(HERE / "smoke" / "midterm.json").write_text(json.dumps(res, indent=1))
print("MIDTERM", json.dumps(res))
sys.exit(0 if res["pass"] else 1)
