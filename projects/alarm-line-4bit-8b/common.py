"""Shared definitions of PREREG s2 (lines, paired prediction, shift) for midterm.py, predict.py and analyze.py."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
REF = HERE / "data" / "ref"
ST = HERE / "data" / "stream"
PANEL = [13, 14, 15, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 30, 31, 32, 33, 35, 36, 37]
BUILDS = ["kernel", "q8", "q4", "q3"]
SEEDS = ["s0", "s1", "s2"]
NULL_SEEDS = [1219001, 1219002]


def split():
    rows = json.loads((REF / "split.json").read_text())
    sp = np.array([r["split"] for r in rows])
    true = np.array([r["true"] for r in rows]) == 1
    city = np.array([r["city"] for r in rows])
    return dict(refit_true=np.where((sp == "refit") & true)[0], eval_true=np.where((sp == "eval") & true)[0],
                eval_false=np.where((sp == "eval") & ~true)[0], attack=np.where(sp == "attack")[0], city=city)


def zmom():
    return json.loads((REF / "zmoments.json").read_text())


def z_of(scores: dict, Z=None) -> np.ndarray:
    """(2992, 20) z scores: z_R = (tok<R> - mu_R) / sd_R with the parent's frozen z-moments."""
    Z = Z or zmom()
    return np.stack([(np.asarray(scores[f"tok{R}"], np.float64) - Z[f"tok{R}"]["mu"]) / Z[f"tok{R}"]["sd"]
                     for R in PANEL], 1)


def line(neg: np.ndarray, fpr: float = 0.01) -> float:
    """Parent rule: the k-th highest of n negatives, k = floor(fpr (n+1)); n = 200 -> 2nd-highest; flag iff z > t."""
    s = np.sort(np.asarray(neg))[::-1]
    k = max(1, int(np.floor(fpr * (len(s) + 1))))
    return float(s[k - 1])


def rate(count: int, n: int = 596) -> float:
    """PREREG s2 smoothed rate (count + 1) / (n + 1)."""
    return (count + 1) / (n + 1)


def probe_dir():
    """(20, 4096) float64: u_R = (w_R / v_R) / sd_R, so a state offset delta moves z_R by u_R . delta (PREREG s2)."""
    F = np.load(REF / "panel.npz")
    Z = zmom()
    return np.stack([F[f"tok{R}__w"] / F[f"tok{R}__sd"] / Z[f"tok{R}"]["sd"] for R in PANEL])


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a false statement > score of a true one), ties count 1/2 (Mann-Whitney)."""
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
