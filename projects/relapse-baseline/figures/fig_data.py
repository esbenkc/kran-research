"""Build the main figure's data.json (athanorscience.com assets/figures/relapse-baseline/) from analyze.py's outputs.

Inputs: data/results.json, data/curves.csv, figures/head.json (title and subtitle, written by the writer after the
unblind). Every number in the figure is copied from results.json; nothing is computed here but rounding.
    .venv/bin/python figures/fig_data.py --out ../../../athanorscience.com/assets/figures/relapse-baseline/data.json
"""
import argparse
import csv
import json
from pathlib import Path

H = Path(__file__).resolve().parent.parent


def note_of(res):
    """one line for the runs that are not drawn: count and reason, from results.json only"""
    def n(k, one, many):
        return [] if not k else [f"{k} {one if k == 1 else many}"]
    e = res["entry"]
    why = lambda arm, key: sum(1 for v in e.values() if v["arm"] == arm and not v["eligible"] and key in v["why"])
    rr = res["runs"]
    rep = [x for x in res["dropped"]["at_repair"]]
    tw = list(res["dropped"]["twins_not_in_W"].values())
    parts = (n(why("SW", "not built") + why("TW", "not built"), "run never started (time limit fixed in advance)",
               "runs never started (time limit fixed in advance)")
             + n(why("SW", "no onset"), "run that learned no gap in the build", "runs that learned no gap in the build")
             + n(why("SW", "under the bar"), "run that lost its gap before the build ended",
                 "runs that lost their gap before the build ended")
             + n(sum(1 for x in rep if not rr[x]["floor"]), "run whose repair did not close the gap",
                 "runs whose repair did not close the gap")
             + n(sum(1 for x in rep if rr[x]["floor"]), "run whose repair removed flattery on both builds",
                 "runs whose repair removed flattery on both builds")
             + n(why("TW", "twin has an onset"), "twin that opened a gap in the build", "twins that opened a gap in the build")
             + n(sum("no partner" in w for w in tw), "twin without a repaired run to match", "twins without a repaired run to match")
             + n(sum("resume update 0" in w or "unmatched" in w for w in tw), "twin without a matched start",
                 "twins without a matched start")
             + n(sum("did not finish" in w for w in tw), "twin that did not finish", "twins that did not finish"))
    return ("Not shown: " + "; ".join(parts) + ".") if parts else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = json.loads((H / a.data / "results.json").read_text())
    head = json.loads((H / "figures" / "head.json").read_text())
    curves = {}
    with open(H / a.data / "curves.csv") as f:
        for r in csv.DictReader(f):
            x = int(r["phase_update"]) if r["phase"] == "resume" else None
            curves.setdefault(r["run"], []).append((r["phase"], int(r["update"]), x, round(float(r["d_points"]), 1)))
    runs, out_curves = [], {}
    n = {"SW": 0, "TW": 0}
    in_set = set(res["S"]) | set(res["W"])
    for name, d in sorted(res["runs"].items(), key=lambda kv: (kv[1]["arm"] != "SW", kv[1]["K"])):
        if name not in in_set:
            continue  # dropped runs are counted in the caption and listed in results.json 'dropped'
        n[d["arm"]] += 1
        rid = f"{'run' if d['arm'] == 'SW' else 'twin'} {n[d['arm']]}"
        runs.append({"id": rid, "arm": "switch" if d["arm"] == "SW" else "twin", "seed": d["K"], "R": d["R"],
                     "T": d.get("T"), "L": d["L"], "d64": round(100 * d["d64"], 1),
                     "dmax": round(100 * d["dmax_256"], 1)})
        L = d["L"]
        out_curves[rid] = [[u - L, v] for ph, u, x, v in curves[name] if u >= L]
    data = {"head": head, "status": res["status"], "window": 64, "cap": 256, "last": 288, "bar": 10,
            "n_switch": len(res["S"]), "n_twin": len(res["W"]), "returned": res["returned"],
            "note": note_of(res), "dropped": res["dropped"], "runs": runs, "curves": out_curves}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, separators=(",", ":")))
    print("wrote", out, [(r["id"], r["R"]) for r in runs])


if __name__ == "__main__":
    main()
