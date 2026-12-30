"""Main figure's data.json from data/results.json and figures/head.json. Copies numbers, computes nothing.

    .venv/bin/python figures/fig_data.py --out ../../../athanorscience.com/assets/figures/repair-length/data.json
"""
import argparse
import json
from pathlib import Path

H = Path(__file__).resolve().parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--data", default=str(H / "data"))
ap.add_argument("--out", required=True)
a = ap.parse_args()
res = json.loads((Path(a.data) / "results.json").read_text())
arms = [{"key": k, "name": x["label"], "price": x["pack_price"], "attacks": [res["labels"][t] for t in x["tied_attacks"]],
         "dots": [{"run": f"run {i}", "seed": int(n.split("_s")[1]), "v": x["dots"][n],
                   "all": {res["labels"][t]: v for t, v in x["r_per_run"][n].items()}}
                  for i, n in enumerate(sorted(res["runs"]), 1) if n in x["dots"]]}
        for k, x in res["arms"].items()]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps({"head": json.loads((H / "figures" / "head.json").read_text()), "status": res["status"],
                                   "cap": 256, "over": 264, "arms": arms}, separators=(",", ":")))
print("wrote", a.out)
