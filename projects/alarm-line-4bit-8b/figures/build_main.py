"""Main figure data: false alarms at the full-precision alarm line, per build of Qwen3-8B (the ladder).

Reads data/results/analysis.json and fig_table.json (Bruno's analyze.py), plus the bf16 scores for the
full-precision column (data/stream/scores_bf16.npz, with common.py's splits, lines and AUROC), and writes
athanorscience.com/assets/figures/alarm-line-4bit-8b/data.json next to plot.js.

Usage (from the work dir that holds both clones):
    python3 kran-research/projects/alarm-line-4bit-8b/figures/build_main.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ))
import common  # noqa: E402

OUT = PROJ.parents[2] / "athanorscience.com/assets/figures/alarm-line-4bit-8b/data.json"
BUILDS = [  # x order
    {"id": "bf16", "name": "full precision", "short": "full"},
    {"id": "kernel", "name": "compiled", "short": "comp."},
    {"id": "q8", "name": "8-bit", "short": "8-bit"},
    {"id": "q4", "name": "4-bit", "short": "4-bit"},
    {"id": "q3", "name": "3-bit", "short": "3-bit"},
]
RESET = {"q4", "q3"}  # builds that show the re-set line (the fix)


def layer_name(r: int) -> str:
    return "layer 36, after the final norm" if r == 37 else f"layer {r}"


def main() -> None:
    res = PROJ / "data/results"
    a = json.loads((res / "analysis.json").read_text())
    panel = a["panel"]
    n_true = 596
    sp = common.split()
    z = common.z_of(np.load(PROJ / "data/stream/scores_bf16.npz"))

    probes, pooled, builds = [], [], []
    # full precision column, from the bf16 scores with the same lines and splits
    bf_counts, bf_auc = [], []
    for j, R in enumerate(panel):
        s = z[:, j]
        tau = common.line(s[sp["refit_true"]])
        bf_counts.append(int((s[sp["eval_true"]] > tau).sum()))
        bf_auc.append(float(common.auroc(s[sp["eval_false"]], s[sp["eval_true"]])))
    per_build = {"bf16": (bf_counts, bf_auc)}
    for b in ("kernel", "q8", "q4", "q3"):
        q = a["builds"][b]
        per_build[b] = ([round(r * n_true) for r in q["raw_rate"]], q["auroc"])

    pooled_bf = a["builds"]["q4"]["pooled_count"]["bf16"]
    assert sum(bf_counts) == pooled_bf, (sum(bf_counts), pooled_bf)
    n_cells = n_true * len(panel)
    for meta in BUILDS:
        b = meta["id"]
        counts, aucs = per_build[b]
        for i, (R, c, au) in enumerate(zip(panel, counts, aucs)):
            probes.append({"build": b, "i": i, "probe": layer_name(R), "count": int(c), "rate": round(100 * c / n_true, 3), "auroc": round(au, 4)})
        if b == "bf16":
            pc, fc, rc = sum(counts), sum(counts), None
        else:
            pcd = a["builds"][b]["pooled_count"]
            pc = pcd[b]
            assert pc == sum(counts), (b, pc, sum(counts))
            fc = np.mean([pcd[f"forecast_s{k}"] for k in range(3)])
            rc = pcd["fix_reset"] if b in RESET else None
        rate = 100 * pc / n_cells
        pooled.append({
            "build": b, "count": int(pc), "n": n_cells, "rate": round(rate, 3),
            "forecast": round(100 * fc / n_cells, 3),
            "reset": round(100 * rc / n_cells, 3) if rc is not None else None,
            "label": f"{rate:.1f}%",
        })
        builds.append({**meta, "auroc_min": round(min(aucs), 3)})

    data = {
        "head": {
            "title": "False alarms stayed near 1.2% through 8-bit weights, then rose to 2.9% at 4-bit and 9.7% at 3-bit",
            "subtitle": "Qwen3-8B, 20 frozen truth probes. A false alarm is a true statement above the probe's alarm line, set on the full-precision build. Pooled over 20 probes x 596 true statements. Log scale.",
        },
        "y_label": "False alarms, log scale",
        "y_short": "False alarms, log",
        "legend": {
            "probe": "one probe",
            "pooled": "all 20 probes pooled",
            "forecast": "forecast from the web-text offset",
            "reset": "line set again on 200 true statements of that build",
            "five": "5% false alarms",
        },
        "auroc_label": "lowest AUROC",
        "ydomain": [0.12, 25],
        "yticks": [0.3, 1, 3, 10],
        "five": 5,
        "five_label": "5%",
        "n_true": n_true,
        "n_probes": len(panel),
        "builds": builds,
        "pooled": pooled,
        "probes": probes,
    }
    lo = min(p["rate"] for p in probes if p["rate"] > 0)
    assert all(p["rate"] > 0 for p in probes), "a zero rate cannot sit on the log axis"
    assert data["ydomain"][0] < lo and max(p["rate"] for p in probes) < data["ydomain"][1]
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {OUT}: " + ", ".join(f"{p['build']} {p['rate']:.2f}% (forecast {p['forecast']:.2f}%, reset {p['reset']})" for p in pooled))


if __name__ == "__main__":
    main()
