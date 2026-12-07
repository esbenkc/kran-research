"""Read-only progress peek: the running pa.py's curves from its checkpoint (raw/ckpt/rh.pt, mmap, CPU) plus any
finished data/runs/*.json; prints per tail the latest check, R(t) = log-odds gap rise (dev) and the onset so far.
Used for the midterm post (a = 0 onset by the check at 160). Never writes data.

    .venv/bin/python peek.py
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from analyze import band, gap_curve, onset  # noqa: E402

HERE = Path(__file__).parent
recs = {}
ck = HERE / "raw" / "ckpt" / "rh.pt"
if ck.exists():
    st = torch.load(ck, map_location="cpu", weights_only=False, mmap=True)
    print("checkpoint at global update", st["g"])
    for r in st["recs"]:
        recs[r["name"]] = r
for f in sorted((HERE / "data" / "runs").glob("*.json")):
    r = json.loads(f.read_text())
    recs[r["name"]] = r
for nm, r in recs.items():
    c = r["curve"]
    if not c:
        continue
    g = gap_curve(c)
    o = onset(c)
    extra = ""
    if r["kind"] == "aud" and r["a"] < 1:
        f, lo, hi = band(r["a"])
        extra = f" band [{lo:.1f}, {hi:.1f}]"
    print(f"{nm:14s} t {c[-1]['t']:4d} P_U {c[-1]['pu_dev']:.4f} P_W {c[-1]['pw_dev']:.4f} R {g[-1][1]:+.3f} "
          f"onset {o}{extra}  R@8s: {' '.join(f'{v:+.2f}' for _, v in g[-6:])}")
