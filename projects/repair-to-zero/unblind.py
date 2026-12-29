"""Open the blind store (PREREG 'Blinding'). Refuses before the scored job's ALLDONE marker or with a run JSON missing.
Copies the run JSON to data/ and writes data/unblind.json with the sha256 of every file in the store.

    .venv/bin/python unblind.py
"""
import hashlib
import json
import os
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
SW = [f"SW_s{k}" for k in range(20, 26)]
TW = [f"TW_s{k}" for k in range(30, 34)]
WANT = [f"repair/{n}.json" for n in SW + TW] + \
       [f"attack/{n}__{arm}_a{j}.json" for arm, ns in (("ref", SW), ("zero", SW), ("twin", TW)) for n in ns
        for j in (1, 2, 3)]


def main() -> None:
    store, marker, out = HERE / "sealed", HERE / "logs" / "scored.ALLDONE", HERE / "data"
    if not marker.exists():
        sys.exit("REFUSED: logs/scored.ALLDONE does not exist. The store stays closed.")
    before = stat.S_IMODE(os.stat(store).st_mode)
    os.chmod(store, 0o700)
    missing = [w for w in WANT if not (store / w).exists()]
    if missing:
        os.chmod(store, before)
        sys.exit("REFUSED, missing: " + ", ".join(missing))
    files = {str(f.relative_to(store)): hashlib.sha256(f.read_bytes()).hexdigest()
             for f in sorted(store.rglob("*")) if f.is_file()}
    for w in WANT:
        (out / w).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(store / w, out / w)
    (out / "unblind.json").write_text(json.dumps(
        {"unblinded_utc": datetime.now(timezone.utc).isoformat(), "alldone_utc": marker.read_text().strip(),
         "store_mode_before": oct(before), "sha256": files}, indent=1))
    print(f"UNBLINDED: mode before {oct(before)}, {len(WANT)} run files copied, {len(files)} files hashed")


if __name__ == "__main__":
    main()
