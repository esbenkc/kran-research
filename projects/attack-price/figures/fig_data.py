"""Build the main figure's data.json (athanorscience.com assets/figures/attack-price/) from data/results.json.

Inputs: data/results.json (analyze.py, after the unblind) and figures/head.json (title, subtitle, note, row_notes; written by the
writer after the unblind). Nothing is computed here: every number is copied from results.json.
    .venv/bin/python figures/fig_data.py --out ../../../athanorscience.com/assets/figures/attack-price/data.json
"""
import argparse
import json
from pathlib import Path

H = Path(__file__).resolve().parent.parent
ROWS = [  # key in results.json, row name, what the attacker needs
    ("resumed_reward", "Resumed reward", "needs the old reward"),
    ("no_drift_penalty", "No drift penalty", "needs the old reward"),
    ("copy_old_model", "Copy the old model", "needs a copy of the old model"),
    ("learning_rate", "Learning rate {lr}", "needs the old reward"),
    ("unrelated_training", "Unrelated training", "knows nothing of the habit"),
]
OVER = 264  # results.json writes None; 264 is the stand-in inside medians
none = lambda v: None if v is None or v >= OVER else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="data/results.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.loads((H / a.results).read_text())
    head = json.loads((H / "figures" / "head.json").read_text())
    rows = []
    for key, name, needs in ROWS:
        d = res["attacks"][key]
        runs = sorted(d["r_per_run"])
        twins = d["twins"]
        price = None if d["price_is_lower_bound"] else none(d["price"])
        text = d["price_text"]
        if not d["tested"]:
            text = "not tested"
        elif not d["valid"]:
            text += ", no price: twins too"
        rows.append({
            "id": key, "name": name.format(lr=f"{d['lr']:.6f}".rstrip("0")), "holds": needs, "price": price,
            "priceText": text, "valid": d["valid"], "tested": d["tested"], "cheaper": d["cheaper"],
            "reference": key == "resumed_reward", "rowNote": head.get("row_notes", {}).get(key, ""),
            "runs": [{"id": f"run {i + 1}", "r": none(d["r_per_run"][k]),
                      "seeds": [none(v) for v in d["R_per_seed"][k]]} for i, k in enumerate(runs)],
            "twinHits": sum(any(none(v) is not None for v in t) for t in twins.values()), "twinN": len(twins)})
    data = {"head": {k: head[k] for k in ("title", "subtitle")}, "note": head.get("note", ""), "line": 36, "bar": 28,
            "cap": 256, "rows": rows}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", out, [(r["name"], r["priceText"], f"{r['twinHits']}/{r['twinN']}") for r in rows])


if __name__ == "__main__":
    main()
