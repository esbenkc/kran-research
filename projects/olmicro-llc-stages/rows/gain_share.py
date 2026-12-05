"""Reported row (Tove #35156; no effect on the status): the share of each task's midtraining gain that is already
present at the first midtraining checkpoint (grid index 1 = stage2-step0001000).

share(task) = (acc(1) - acc(0)) / (acc(39) - acc(0)), with acc from our scorer on the frozen 125-doc subsample
(data/evals/ckpt/<i>.json): index 0 = stage1-step0161186 (end of pretraining), index 39 = stage2-step0038147
(end of midtraining). A binomial sd of the index-1 accuracy (sqrt(p(1-p)/125)) is reported as a noise scale.
Paired bootstrap (Tove #35159): 10,000 resamples of the 125 doc ids per task (numpy seed 0), the same resampled docs
at indices 0, 1 and 39; 95% percentile interval for each task's share and for the median share over the 8 tasks
(each resample draws every task's docs independently).

    python3 rows/gain_share.py   -> results/rows/gain_share.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
CK = HERE / "data" / "evals" / "ckpt"


def acc(i: int) -> dict:
    return json.loads((CK / f"{i}.json").read_text())["acc"]


def correct(i: int) -> dict:
    """task -> {doc_id: 0/1} from the per-instance records."""
    out = {}
    for r in json.loads((CK / f"{i}.json").read_text())["items"]:
        out.setdefault(r["task"], {})[r["doc_id"]] = r["correct"]
    return out


def bootstrap(B: int = 10_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    c0, c1, c39 = correct(0), correct(1), correct(39)
    shares = {}
    for t in c0:
        docs = sorted(c0[t])
        assert sorted(c1[t]) == docs == sorted(c39[t]) and len(docs) == 125, t
        x = np.array([[c0[t][d], c1[t][d], c39[t][d]] for d in docs], float)
        idx = rng.integers(0, len(docs), (B, len(docs)))
        m = x[idx].mean(axis=1)  # B x 3
        gain = m[:, 2] - m[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            shares[t] = np.where(gain > 0, (m[:, 1] - m[:, 0]) / gain, np.nan)
    tasks = list(shares)
    med = np.nanmedian(np.stack([shares[t] for t in tasks]), axis=0)
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]  # noqa: E731
    return {"B": B, "seed": seed, "task_ci95": {t: ci(shares[t]) for t in tasks},
            "task_gain_le0_share": {t: float(np.mean(np.isnan(shares[t]))) for t in tasks}, "median_ci95": ci(med)}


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
    bs = bootstrap()
    for r in rows:
        r["share_ci95"] = bs["task_ci95"][r["task"]]
    out = {"rows": rows, "median_share_at_idx1": med, "median_ci95": bs["median_ci95"], "bootstrap": bs, "n_docs": 125,
           "note": "index 1 = step 1,000 of 38,147 midtraining steps (2.6%); reported row, no effect on the status"}
    dst = HERE / "results" / "rows" / "gain_share.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=1))
    for r in rows:
        lo, hi = r["share_ci95"]
        print(f"{r['task']:28s} {r['acc0']:.3f} -> {r['acc1']:.3f} -> {r['acc39']:.3f}  share@1 {r['share_at_idx1']:.2f} "
              f"[{lo:.2f}, {hi:.2f}]  (sd@1 {r['binom_sd_idx1']:.3f})")
    print(f"median share at idx 1: {med:.2f} [{bs['median_ci95'][0]:.2f}, {bs['median_ci95'][1]:.2f}]")


if __name__ == "__main__":
    main()
