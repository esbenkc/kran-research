"""Mark failed sweep chunks for ONE retry (PREREG s3 (b)): a chunk whose reply errored or did not parse.

    uv run python projects/oversight-sweeps/retry.py SWEEPDIR

Renames SWEEPDIR/<tag>/<role>.<k>.json to <role>.<k>.failed (kept as the record) unless a .failed file already
exists for it (then it was retried once already and stays as it is). Rerun sweep.py afterwards.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    n = 0
    for f in sorted(Path(sys.argv[1]).glob("*/*.json")):
        r = json.loads(f.read_text())
        if (r.get("error") or r.get("parse_error")) and not f.with_suffix(".failed").exists():
            f.rename(f.with_suffix(".failed"))
            n += 1
            print("retry", f)
    print(f"marked {n} chunks for one retry")


if __name__ == "__main__":
    main()
