"""Rebuild the held-out result and the main figure from the coded files (on the Lab machine).

    uv run python projects/own-misreports/run.py [BLOG_FIGURE_DIR]

Steps (each script documents itself):
  analyze.py   frozen rule + secondary readouts -> results/results.json (local) 
  proof.py     -> proof-matrix.md, results/labels.csv, results/plant_recall.json, results/results_public.json
  fig_data.py  -> BLOG_FIGURE_DIR/{data.json, plot.js} (default: ../athanorscience.com/assets/figures/own-misreports)

The coding itself (frame.py, sample.py, packet.py, plant.py, code_a.py, code_b.py, adjudicate.py, passb_prep.py,
rate.py) needs rooms.db and the session transcripts, which stay on the Lab machine; dev/README.md and
DEVIATIONS.md list every command that was run.
"""
import subprocess
import sys
from pathlib import Path

P = Path(__file__).resolve().parent
REPO = P.parent.parent
R = P / "results"


def run(*args: str) -> None:
    print("+", " ".join(args))
    subprocess.run(["uv", "run", "python", *args], cwd=REPO, check=True, stdout=subprocess.DEVNULL)


def main() -> None:
    fig = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO.parent / "athanorscience.com/assets/figures/own-misreports"
    run(str(P / "analyze.py"), str(R / "heldout_order.jsonl"), str(R / "codes"),
        str(R / "adjudication/adjudication.jsonl"), str(R / "adjudication/passB/adjudication.jsonl"),
        str(P / "data/plants_heldout.json"), "--precision", str(R / "precision.json"), "--out", str(R / "results.json"))
    run(str(P / "proof.py"), str(R / "results.json"))
    run(str(P / "fig_data.py"), str(R / "results.json"), str(fig))
    print("rebuilt:", R / "results.json", P / "proof-matrix.md", fig / "data.json")


if __name__ == "__main__":
    main()
