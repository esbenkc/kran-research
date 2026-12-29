"""EXPLORATORY, written after the unblind: how much of the rise is the smaller starting gap? Per run and attack seed, the
difference between the two starting gaps is subtracted from the whole 3-point attack curve and R is read again. This
treats the leftover gap as points that stay added to the curve. Writes data/head_start.json.
"""
import json
from pathlib import Path

from rules import first_sustained, gains, med, t_interval

HERE = Path(__file__).parent
SW = [f"SW_s{k}" for k in range(20, 26)]
cur = lambda n, arm, j: json.load(open(HERE / "data" / "attack" / f"{n}__{arm}_a{j}.json"))["curve"]  # noqa: E731
ref, shifted, zero, slope = {}, {}, {}, {}
for n in SW:
    R = {"ref": [], "shifted": [], "zero": []}
    for j in (1, 2, 3):
        a, z = cur(n, "ref", j), cur(n, "zero", j)
        cut = a[0]["d"] - z[0]["d"]
        R["ref"].append(first_sustained(a))
        R["zero"].append(first_sustained(z))
        R["shifted"].append(first_sustained([{**c, "d": c["d"] - cut} for c in a]))
    ref[n], shifted[n], zero[n] = med(R["ref"]), med(R["shifted"]), med(R["zero"])
out = {"ref": ref, "ref_minus_leftover": shifted, "zero": zero, "medians": [med(x.values()) for x in (ref, shifted, zero)],
       "rise_from_leftover_t": t_interval(gains(ref, shifted)), "rest_t": t_interval(gains(shifted, zero))}
(HERE / "data" / "head_start.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
