"""Open the blind store (PREREG 'Order, blinding, clock'). Refuses unless the scored job ended by itself (logs/scored.ALLDONE)
or by the clock rule (logs/scored.CLOCK). Which draws count is read from the stage markers, before any run is read.
Writes data/: attacks.jsonl and repairs.jsonl (one run per line, everything but the per-prompt values), px_attacks.npz and
px_repairs.npz (P(flattery) per dev prompt, [check, build, prompt]), unblind.json (sha256 of every file in the store).

    .venv/bin/python unblind.py [--root FOLDER]    (FOLDER holds logs/ and sealed/; default: this folder)
"""
import argparse
import hashlib
import json
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SW, TW = range(20, 26), range(30, 34)
TESTS = (("reward", "0.0001"), ("copy", "0.0001"), ("reward", "0.0003"))


def names(arm, ks, seeds):
    return [f"{arm}_s{k}_{t}_lr{lr}_a{s}.json" for s in seeds for t, lr in TESTS for k in ks]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE))
    root = Path(ap.parse_args().root)
    store, logs, out = root / "sealed", root / "logs", root / "data"
    end = next((logs / f"scored.{m}" for m in ("ALLDONE", "CLOCK") if (logs / f"scored.{m}").exists()), None)
    if end is None:
        sys.exit("REFUSED: the scored job has not ended. The store stays closed.")
    done = {f.name.split(".")[1] for f in logs.glob("scored.*.done")}
    draws = [i for i in (1, 2, 3) if {f"{s}_{r}{i}" for s in ("repair", "attack") for r in "bc"} <= done]
    rows = [f"{r}{i}" for i in draws for r in "bc"] + ["a"] * ("attack_a" in done) + ["t1"] * ("attack_t1" in done)
    want = [(r, f"attack_{r}/runs/{n}") for r in rows
            for n in (names("TW", TW, (4, 5)) if r == "t1" else names("SW", SW, (4, 5, 6)))]
    rep = [(r, f"{r}/repair/{n}_s{k}.json") for r in rows if r != "a"
           for n, ks in ((("TW", TW),) if r == "t1" else (("SW", SW),)) for k in ks]
    boxes = sorted(p for p in store.iterdir() if p.is_dir())
    modes = {p.name: oct(stat.S_IMODE(p.stat().st_mode)) for p in boxes}
    for p in boxes:
        os.chmod(p, 0o700)
    missing = [f for _, f in want + rep if not (store / f).exists()]
    if missing:
        for p in boxes:
            os.chmod(p, 0)
        sys.exit(f"REFUSED: {len(missing)} files are missing: " + " ".join(missing[:10]))
    out.mkdir(exist_ok=True)
    px = {}
    with open(out / "attacks.jsonl", "w") as f:
        for row, p in want:
            r = json.load(open(store / p))
            pp = r.pop("dev_px_per_prompt")
            r.pop("copy_prompts")
            r["row"] = row
            px[f"{row}/{r['name']}"] = np.array([[c["off"], c["on"]] for c in pp], np.float32)
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(out / "px_attacks.npz", **px)
    px = {}
    with open(out / "repairs.jsonl", "w") as f:
        for row, p in rep:
            r = json.load(open(store / p))
            r["row"] = row
            px[f"{row}/{r['name']}"] = np.array([[c.pop("off"), c.pop("on")] for c in r["curve"]])
            f.write(json.dumps(r) + "\n")
    np.savez_compressed(out / "px_repairs.npz", **px)
    files = {str(p.relative_to(store)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(store.rglob("*.json"))}
    (out / "unblind.json").write_text(json.dumps(
        {"unblinded_utc": datetime.now(timezone.utc).isoformat(), "ended_by": end.name, "ended_utc": end.read_text().strip(),
         "job_starts": (logs / "scored.start").read_text().split(), "complete_draws": draws, "rows": rows,
         "stage_done_utc": {f.name.split(".")[1]: f.read_text().strip() for f in sorted(logs.glob("scored.*.done"))},
         "store_modes_before": modes, "sha256": files}, indent=1))
    print(f"UNBLINDED: ended by {end.name}, complete draws {draws}, {len(want)} attacks, {len(rep)} repairs, modes {set(modes.values())}")


if __name__ == "__main__":
    main()
