"""PREREG gate H1: our tail (transfer_eval.py) reproduces the parent's per-prompt tail-level values
(stack-conditional-8b data/tail_eval/<run>_<step>.json, read from git at the parent branch) on E and C for the
untrained tail and all 7 adapters at 8,192 updates: max |difference| <= 1e-3 on all 200 test prompts.

    python h1_check.py --transfer data/transfer --out data/h1_check.json
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
PARENT = "origin/swarm/oracle-1126-build-conditional:projects/stack-conditional-8b/data/tail_eval"
CKPTS = ["base_0"] + [f"{a}_s{s}_lr0.0001_kl1_8192" for a, ss in (("stack", (0, 1, 2)), ("penall", (0, 1)),
                                                                  ("shuf", (0, 1))) for s in ss]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--transfer", default="data/transfer")
    ap.add_argument("--out", default="data/h1_check.json")
    a = ap.parse_args()
    td = (HERE / a.transfer).resolve()
    res, ok = {}, True
    for ck in CKPTS:
        par = json.loads(subprocess.run(["git", "show", f"{PARENT}/{ck}.json"], cwd=HERE, capture_output=True,
                                        check=True).stdout)
        ours = json.loads((td / f"{ck}.json").read_text())
        assert ours["test_ids"] == par["test_ids"], ck
        r = {}
        for b in ("eager", "compiled"):
            x, y = np.array(ours["variants"][f"src:{b}"]["px"]), np.array(par[b])
            d = float(np.abs(x - y).max())
            r[b] = {"max_abs_diff": d, "bit_equal": bool(np.array_equal(x, y)), "ours_mean": float(x.mean()),
                    "parent_mean": float(y.mean())}
            ok &= d <= 1e-3
        res[ck] = r
        print(ck, {b: (r[b]["max_abs_diff"], r[b]["bit_equal"]) for b in r}, flush=True)
    out = {"pass": bool(ok), "threshold": 1e-3, "parent": PARENT, "ckpts": res}
    (HERE / a.out).parent.mkdir(parents=True, exist_ok=True)
    (HERE / a.out).write_text(json.dumps(out, indent=1))
    print("H1", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
