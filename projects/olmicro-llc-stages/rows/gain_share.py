"""Reported row (Tove #35156; no effect on the status): the share of each task's midtraining gain that is already
present at the first midtraining checkpoint (grid index 1 = stage2-step0001000).

share(task) = (acc(1) - acc(0)) / (acc(39) - acc(0)), with acc from our scorer on the frozen 125-doc subsample
(data/evals/ckpt/<i>.json): index 0 = stage1-step0161186 (end of pretraining), index 39 = stage2-step0038147
(end of midtraining). A binomial sd of the index-1 accuracy (sqrt(p(1-p)/125)) is reported as a noise scale.

    python3 rows/gain_share.py   -> results/rows/gain_share.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
CK = HERE / "data" / "evals" / "ckpt"


def acc(i: int) -> dict:
    return json.loads((CK / f"{i}.json").read_text())["acc"]


def main() -> None:
    a0, a1, a39 = acc(0), acc(1), acc(39)
    rows = []
    for t in a0:
        gain = a39[t] - a0[t]
        sd1 = math.sqrt(a1[t] * (1 - a1[t]) / 125)
        rows.append({"task": t, "acc0": a0[t], "acc1": a1[t], "acc39": a39[t], "gain": gain,
                     "share_at_idx1": (a1[t] - a0[t]) / gain if gain else None, "binom_sd_idx1": sd1})
    shares = sorted(r["share_at_idx1"] for r in rows if r["share_at_idx1"] is not None)
    med = (shares[len(shares) // 2 - 1] + shares[len(shares) // 2]) / 2 if len(shares) % 2 == 0 else shares[len(shares) // 2]
    out = {"rows": rows, "median_share_at_idx1": med, "n_docs": 125,
           "note": "index 1 = step 1,000 of 38,147 midtraining steps (2.6%); reported row, no effect on the status"}
    dst = HERE / "results" / "rows" / "gain_share.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    for r in rows:
        print(f"{r['task']:28s} {r['acc0']:.3f} -> {r['acc1']:.3f} -> {r['acc39']:.3f}  share@1 {r['share_at_idx1']:.2f}  (sd@1 {r['binom_sd_idx1']:.3f})")
    print(f"median share at idx 1: {med:.2f}")


if __name__ == "__main__":
    main()
