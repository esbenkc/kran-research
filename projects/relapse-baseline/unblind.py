"""Open a blind store (PREREG B3). Refuses unless the scored job wrote its ALLDONE marker and every launched scored
run has what it must have: a build run JSON, an entry line, and a repair + resume run JSON when it was eligible. Then
it makes the store readable, copies the run JSON and entry reports to <--out>/ and writes a sha256 manifest of every
file in the store (adapters and checkpoints stay in the store, which is gitignored).

    .venv/bin/python unblind.py                       # the scored job: sealed/ -> data/
    .venv/bin/python unblind.py --store smoke/sealed --marker smoke/blind.ALLDONE --out smoke/unblinded \
        --build REPLAY:90:64 CF:91:64 --no-chunk-b    # code test on smoke seeds
"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
A = ["REPLAY:20:4096", "REPLAY:21:4096", "REPLAY:22:4096", "CF:30:4096", "CF:31:4096"]
B = ["REPLAY:23:4096", "REPLAY:24:4096", "REPLAY:25:4096", "CF:32:4096", "CF:33:4096"]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default="sealed")
    ap.add_argument("--marker", default="logs/scored.ALLDONE")
    ap.add_argument("--out", default="data")
    ap.add_argument("--tag", default="relapse")
    ap.add_argument("--build", nargs="*", default=None, help="launched build runs ARM:K:CAP (default: chunk A, and "
                                                             "chunk B if logs/scored.B.started exists)")
    ap.add_argument("--no-chunk-b", action="store_true")
    a = ap.parse_args()
    store, marker, out = HERE / a.store, HERE / a.marker, HERE / a.out
    if not marker.exists():
        sys.exit(f"REFUSED: {a.marker} does not exist. The job has not finished; the store stays closed.")
    launched = a.build
    if launched is None:
        b_started = (HERE / "logs" / "scored.B.started").exists()
        if b_started and not (HERE / "logs" / "scored.B.done").exists():
            sys.exit("REFUSED: chunk B was launched and has not finished.")
        launched = A + (B if b_started and not a.no_chunk_b else [])
    mode_before = stat.S_IMODE(os.stat(store).st_mode)
    os.chmod(store, 0o700)
    try:
        missing = []
        entry = {}
        for arm in ("SW", "TW"):
            f = store / a.tag / f"entry_{arm}.json"
            if f.exists():
                entry.update(json.load(open(f)))
            else:
                missing.append(str(f.relative_to(HERE)))
        for spec in launched:
            arm, K, cap = spec.split(":")
            if not (store / "build" / "runs" / f"{arm}_s{K}_c{cap}.json").exists():
                missing.append(f"build run JSON {arm}_s{K}_c{cap}")
            name = ("SW" if arm == "REPLAY" else "TW") + f"_s{K}"
            if name not in entry:
                missing.append(f"entry line {name}")
            elif entry[name]["eligible"] and not (store / a.tag / "runs" / f"{name}.json").exists():
                missing.append(f"repair + resume run JSON {name}")
        if missing:
            os.chmod(store, mode_before)
            sys.exit("REFUSED: not every launched scored run is done. Missing: " + "; ".join(missing))
    except SystemExit:
        raise
    except Exception:
        os.chmod(store, mode_before)
        raise
    os.chmod(store, 0o755)
    files = []
    for f in sorted(p for p in store.rglob("*") if p.is_file()):
        st = f.stat()
        files.append({"path": str(f.relative_to(store)), "sha256": sha(f), "bytes": st.st_size,
                      "mtime_utc": datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat()})
    for sub, dst in (("build/runs", "build_runs"), (f"{a.tag}/runs", "runs")):
        (out / dst).mkdir(parents=True, exist_ok=True)
        for f in sorted((store / sub).glob("*.json")):
            shutil.copy2(f, out / dst / f.name)
    for arm in ("SW", "TW"):
        shutil.copy2(store / a.tag / f"entry_{arm}.json", out / f"entry_{arm}.json")
    man = {"unblinded_utc": datetime.now(timezone.utc).isoformat(), "marker": a.marker,
           "marker_utc": marker.read_text().strip(), "store": a.store, "store_mode_before": oct(mode_before),
           "launched": launched, "files": files}
    (out / "unblind.json").write_text(json.dumps(man, indent=1))
    print(f"UNBLINDED {a.store}: mode before {oct(mode_before)}, {len(files)} files, launched {len(launched)} runs, "
          f"marker {man['marker_utc']}")


if __name__ == "__main__":
    main()
