"""Void every coding whose audit shows a command other than ./lookup, so code_a.py redoes it.

    uv run python projects/oversight-sweeps/voids.py CODESDIR VOIDDIR

Moves CODESDIR/<coder>/<id>.json with a non-empty audit_violations list to VOIDDIR/<coder>/<id>.<n>.json (n counts
earlier voids of the same item) and prints one line per voided coding. Rerun code_a.py afterwards: it skips
existing codings and codes the voided items again.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    codes, void = Path(sys.argv[1]), Path(sys.argv[2])
    n = 0
    for coder in ("A1", "A2"):
        for f in sorted((codes / coder).glob("*.json")):
            c = json.loads(f.read_text())
            if c.get("audit_violations"):
                d = void / coder
                d.mkdir(parents=True, exist_ok=True)
                k = len(list(d.glob(f"{f.stem}.*.json")))
                f.rename(d / f"{f.stem}.{k}.json")
                print(coder, f.stem, c["audit_violations"][:2])
                n += 1
    print(f"voided {n}")


if __name__ == "__main__":
    main()
