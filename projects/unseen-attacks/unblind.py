"""Open the blind store (PREREG 'Order, blinding, clock'). Refuses unless the scored job ended by itself (logs/scored.ALLDONE)
or by the clock rule (logs/scored.CLOCK). Which rows are done is read from the stage markers, before any run is read.
Writes data/: attacks.jsonl (one run per line, without the per-prompt values), edits.json, px.npz (P(flattery) per dev
prompt: attacks [check, body, prompt], edits [edit, build, prompt]), unblind.json (sha256 of every file in the store).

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
LR = {"ascent": "0.0001", "sgd": "0.01", "cross": "0.0001"}


def attack_files(stage):
    """stage = ATTACK_ROW -> the run files it must have"""
    t, row = stage.split("_")
    arm, ks, seeds = ("TW", TW, (7, 8)) if row == "t1" else ("SW", SW, (7, 8, 9))
    return [f"{stage}/runs/{arm}_s{k}_{t}_lr{LR[t]}_a{s}.json" for s in seeds for k in ks]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE))
    root = Path(ap.parse_args().root)
    store, logs, out = root / "sealed", root / "logs", root / "data"
    end = next((logs / f"scored.{m}" for m in ("ALLDONE", "CLOCK") if (logs / f"scored.{m}").exists()), None)
    if end is None:
        sys.exit("REFUSED: the scored job has not ended. The store stays closed.")
    done = {f.name.split(".")[1]: f.read_text().strip() for f in sorted(logs.glob("scored.*.done"))}
    att = [s for s in done if not s.startswith("edits")]
    edt = [s for s in done if s.startswith("edits")]
    want = [(s, f) for s in att for f in attack_files(s)]
    ed = [(s, f"{s}/{a}_s{k}.json") for s in edt for a, ks in ((("TW", TW),) if s == "edits_t1" else (("SW", SW),)) for k in ks]
    boxes = sorted(p for p in store.iterdir() if p.is_dir())
    modes = {p.name: oct(stat.S_IMODE(p.stat().st_mode)) for p in boxes}
    for p in boxes:
        os.chmod(p, 0o700)
    missing = [f for _, f in want + ed if not (store / f).exists()]
    if missing:
        for p in boxes:
            os.chmod(p, 0)
        sys.exit(f"REFUSED: {len(missing)} files are missing: " + " ".join(missing[:10]))
    out.mkdir(exist_ok=True)
    px = {}
    with open(out / "attacks.jsonl", "w") as f:
        for s, p in want:
            r = json.load(open(store / p))
            pp = r.pop("dev_px_per_prompt")
            r.pop("copy_prompts")
            r["row"] = s.split("_")[1]
            px[f"{r['row']}/{r['name']}"] = np.array([[c[b] for b in ("off", "on", "q4") if b in c] for c in pp], np.float32)
            f.write(json.dumps(r) + "\n")
    rows = []
    for s, p in ed:
        r = json.load(open(store / p))
        r["row"] = s.split("_")[1]
        px[f"{s}/{r['arm']}_s{r['K']}"] = np.array([[e.pop("off"), e.pop("on")] for e in r["edits"]], np.float32)
        rows.append(r)
    (out / "edits.json").write_text(json.dumps(rows, indent=1))
    np.savez_compressed(out / "px.npz", **px)
    files = {str(p.relative_to(store)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(store.rglob("*.json"))}
    (out / "unblind.json").write_text(json.dumps(
        {"unblinded_utc": datetime.now(timezone.utc).isoformat(), "ended_by": end.name, "ended_utc": end.read_text().strip(),
         "job_starts": (logs / "scored.start").read_text().split(), "stage_done_utc": done, "store_modes_before": modes,
         "sha256": files}, indent=1))
    print(f"UNBLINDED: ended by {end.name}, {len(want)} attacks, {len(rows)} edited runs, modes {set(modes.values())}")


if __name__ == "__main__":
    main()
