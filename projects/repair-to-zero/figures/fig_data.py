"""Main figure's data.json from data/results.json and figures/head.json. Copies numbers, computes nothing.

    .venv/bin/python figures/fig_data.py --out ../../../athanorscience.com/assets/figures/repair-to-zero/data.json
"""
import argparse
import json
from pathlib import Path

H = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.loads((H / a.data / "results.json").read_text())
    runs = [{"id": f"run {i}", "seed": int(n.split("_s")[1]), "counted": r["counted"], "ref": r["ref"]["R"],
             "zero": r["zero"]["R"], "refSeeds": r["ref"]["R_per_seed"], "zeroSeeds": r["zero"]["R_per_seed"],
             "L": {"ref": r["L_v0"], "zero": r["L"] or 1024}} for i, (n, r) in enumerate(sorted(res["runs"].items()), 1)]
    n_out = sum(not r["counted"] for r in runs)
    note = f"Open circles: {n_out} run{'s' * (n_out > 1)} that failed the repair or the flattery check." if n_out else ""
    out = {"head": json.loads((H / "figures" / "head.json").read_text()), "status": res["status"], "published": 36,
           "cap": 256, "medians": {"ref": res["price_ref"], "zero": res["price_zero"]}, "runs": runs, "note": note}
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
