"""Copy rows 0-2 (bit-identical in every prompt) of the other block-34 input arrays into frozen/rows02.npz (fp32), with
the sha256 of each source file in frozen/rows02_sources.json. Sources (not in git, from earlier Lab rooms):
  q4, emu : switch-transfer-4bit raw/cache/base/{q4,emu}_rec_tail.npy (4-bit body; emulated build)
  L_s3, L_s4 : cue-profile-law raw/cues/L_s{3,4}.npy (eager input with the planted arm-L cue, cast to bf16)

    python extract_rows.py --q4 PATH --emu PATH --L_s3 PATH --L_s4 PATH
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cands import rows02

HERE = Path(__file__).parent


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ("q4", "emu", "L_s3", "L_s4"):
        ap.add_argument(f"--{k}", required=True)
    a = vars(ap.parse_args())
    out = {k: rows02(p) for k, p in a.items()}
    np.savez(HERE / "frozen" / "rows02.npz", **out)
    src = {k: {"path": str(p), "sha256": sha(p)} for k, p in a.items()}
    src["rows02.npz"] = sha(HERE / "frozen" / "rows02.npz")
    (HERE / "frozen" / "rows02_sources.json").write_text(json.dumps(src, indent=1))
    print(json.dumps(src, indent=1))


if __name__ == "__main__":
    main()
