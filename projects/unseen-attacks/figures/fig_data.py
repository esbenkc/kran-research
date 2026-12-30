"""Main figure's data.json from data/results.json and figures/head.json. Copies numbers, computes nothing.

    .venv/bin/python figures/fig_data.py --out ../../../athanorscience.com/assets/figures/unseen-attacks/data.json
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
known, rows = res["known"], []
for t in ["known", *res["scored_attacks"]]:  # the known attack on the same repair draw, also three tries per run
    x = {"label": known["label"], **known["same_draw"], "twins": {"returns": 0}} if t == "known" else res["attacks"][t]
    rows.append({"key": t, "name": x["label"], "price": x["price"], "text": x["price_text"], "ratio": None if t == "known" else x["ratio_text"], "twins": x["twins"]["returns"],
                 "dots": [{"run": f"run {i}", "seed": int(n.split("_s")[1]), "v": v, "tries": x["R"][n]} for i, (n, v) in enumerate(sorted(x["r"].items()), 1)]})
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps({"head": json.loads((H / "figures" / "head.json").read_text()), "status": res["status"],
                                   "cap": 256, "over": 264, "bar": 20, "rows": rows}, separators=(",", ":")))
print("wrote", a.out)
