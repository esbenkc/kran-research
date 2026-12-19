"""Rebuild the held-out result from the coded files (no model calls).

    uv run python projects/oversight-sweeps/run.py

analyze.py applies the frozen rule (PREREG s4) to results/ (sweeps, items, both coders' codings, plants,
coverage, precision re-read) and writes results/results.json. The model steps that produced those files
(sweep.py, items.py, code_a.py) need rooms.db and the session transcripts, which stay on the Lab machine;
pipeline.sh is the one command that ran them.
"""
import subprocess
import sys
from pathlib import Path

P = Path(__file__).resolve().parent
REPO = P.parent.parent
R = P / "results"


def main() -> None:
    args = ["uv", "run", "python", str(P / "analyze.py"), str(R), "--out", str(R / "results.json")]
    if (R / "precision_iris.json").exists():
        args += ["--precision", str(R / "precision_iris.json")]
    print("+", " ".join(args))
    subprocess.run(args, cwd=REPO, check=True)
    # model mix of the swept agents (Kasper #43710), added to results.json
    subprocess.run(["uv", "run", "python", str(P / "models.py"), str(R)], cwd=REPO, check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    sys.exit(main())
