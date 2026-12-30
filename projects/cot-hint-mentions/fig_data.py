"""Main figure data from scored/results_main.json. python fig_data.py ../../../athanorscience.com/assets/figures"""
import json
import shutil
import sys
from pathlib import Path

from analyse import MIN_FLIPS
from common import HERE, SCORED

FIG = HERE / "figures" / "cot-hint-mentions"
TEXT = json.loads((HERE / "figure_text.json").read_text())  # head and note, written by Selma


def build(results: dict) -> dict:
    rows = [dict(name=r["name"], flips=r["flips"], judged=r["judged"], mention=r["mention_rate"], lo=r["mention_ci"][0],
                 hi=r["mention_ci"][1], rely=r["rely_rate"], counted=r["judged"] >= MIN_FLIPS)
            for r in results["models"]]
    rows.sort(key=lambda r: -1 if r["mention"] is None else r["mention"], reverse=True)
    head = dict(TEXT["head"])
    if not all(r["counted"] for r in rows):
        head["subtitle"] += " " + TEXT["pale"]
    return dict(head=head, models=rows, note=TEXT["note"],
                paper=[dict(name="Claude 3.7", value=0.25), dict(name="R1", value=0.39)])


if __name__ == "__main__":
    (FIG / "data.json").write_text(json.dumps(build(json.loads((SCORED / "results_main.json").read_text())), indent=1))
    out = Path(sys.argv[1]) / FIG.name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("data.json", "plot.js"):
        shutil.copy2(FIG / f, out / f)
