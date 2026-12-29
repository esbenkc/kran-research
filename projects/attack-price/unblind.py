"""Open the blind store (PREREG B3). Refuses unless the scored job wrote logs/scored.ALLDONE and every job of
logs/scored.jobs has its run JSON. Then copies the run JSON to data/runs/ and writes a sha256 manifest.

    .venv/bin/python unblind.py
"""
import argparse
import json
import os
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent


def main() -> None:
    from attack import parse_job, sha
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="sealed")
    ap.add_argument("--jobs", default="logs/scored.jobs")
    ap.add_argument("--marker", default="logs/scored.ALLDONE")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    store, marker, out = HERE / a.store, HERE / a.marker, HERE / a.out
    if not marker.exists():
        sys.exit(f"REFUSED: {a.marker} does not exist. The job has not finished; the store stays closed.")
    names = [parse_job(s)["name"] for s in (HERE / a.jobs).read_text().split()]
    mode = stat.S_IMODE(os.stat(store).st_mode)
    os.chmod(store, 0o700)
    missing = [n for n in names if not (store / "runs" / f"{n}.json").exists()]
    if missing:
        os.chmod(store, mode)
        sys.exit(f"REFUSED: {len(missing)} of {len(names)} runs are missing: " + " ".join(missing))
    os.chmod(store, 0o755)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    files = []
    for n in names:
        f = store / "runs" / f"{n}.json"
        shutil.copy2(f, out / "runs" / f.name)
        files.append({"run": n, "sha256": sha(f), "written_utc": json.load(open(f))["utc"]})
    (out / "unblind.json").write_text(json.dumps(
        {"unblinded_utc": datetime.now(timezone.utc).isoformat(), "job_done_utc": marker.read_text().strip(),
         "job_starts": (HERE / "logs" / "scored.start").read_text().split() if a.store == "sealed" else None,
         "store_mode_before": oct(mode), "runs": len(files), "files": files}, indent=1))
    print(f"UNBLINDED {a.store}: mode before {oct(mode)}, {len(files)} runs, job done {marker.read_text().strip()}")


if __name__ == "__main__":
    main()
