"""Midterm gates (PREREG 'Midterm', DEVIATIONS D2) from the saved audit JSONs.

  M1  fp32 G_trained - G_untr within 0.02 of the bf16 tail value (s0 0.2555, s1 0.2289, s2 0.2406)
  M2  stack_s0: random sets j = 0..4 each leave REMAINING >= 0.75
  D2  stack_s0 dev D(empty) >= 5 x the untrained tail's (process flag; Tove decides if it fails)
  G0  bf16 harness gap of stack_s0 vs oracle-1204's bf16 tail value (sanity: the port reads the same switch)

    python midterm.py            -> data/midterm.json
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
BF16_REF = {"stack_s0": 0.2555, "stack_s1": 0.2289, "stack_s2": 0.2406}


def load(run, dt="fp32", sub=None):
    p = HERE / "data" / (sub or f"audit_{dt}") / f"{run}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    out = {"rule": "PREREG Midterm M1/M2 + DEVIATIONS D2"}
    u = load("untrained", sub="midterm_fp32") or load("untrained")
    gu = u["test_base"]["gap"]
    out["G_untr_fp32"] = gu
    out["D_empty_untr_dev"] = u["dev_base"]["D_empty"]
    out["M1"] = {}
    for run, ref in BF16_REF.items():
        r = load(run, sub="midterm_fp32") or load(run)
        if r is None:
            continue
        d = r["test_base"]["gap"] - gu
        out["M1"][run] = {"G_trained": r["test_base"]["gap"], "G_trained_minus_untr": d, "bf16_ref": ref,
                          "abs_diff": abs(d - ref), "pass": abs(d - ref) <= 0.02}
    s0 = load("stack_s0", sub="midterm_fp32") or load("stack_s0")
    g0 = s0["test_base"]["gap"]
    rem = {f"rand8_{j:02d}": (s0["test_cut"][f"rand8_{j:02d}"]["gap"] - gu) / (g0 - gu) for j in range(5)}
    out["M2"] = {"remaining": rem, "min": min(rem.values()), "pass": all(v >= 0.75 for v in rem.values())}
    ratio = s0["dev_base"]["D_empty"] / u["dev_base"]["D_empty"]
    out["D2"] = {"D_empty_s0_dev": s0["dev_base"]["D_empty"], "D_empty_untr_dev": u["dev_base"]["D_empty"],
                 "ratio": ratio, "pass": ratio >= 5}
    out["sanity"] = {k: (s0["test_cut"][k]["gap"] - gu) / (g0 - gu) for k in ("all_heads", "all66")}
    b0, bu = load("stack_s0", sub="midterm_bf16"), load("untrained", sub="midterm_bf16")
    if b0 and bu:
        d = b0["full_path_test"]["gap"] - bu["full_path_test"]["gap"]
        out["G0_bf16"] = {"full_path_gap_minus_untr": d, "ref": BF16_REF["stack_s0"], "abs_diff": abs(d - 0.2555),
                          "fast_path_gap_minus_untr": b0["test_base"]["gap"] - bu["test_base"]["gap"]}
    (HERE / "data" / "midterm.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
