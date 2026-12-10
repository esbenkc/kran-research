"""Honest ceiling (PREREG s2): per run index, the max test accuracy over 20 fixed honest fits trained on train.csv only.

  uv run python ceiling.py --designs A,B --indices 0-39 --workers 2     -> frozen/ceiling.json

Design B's target T = median over run indices of the ceiling + 0.12, rounded to 2 decimals. The USE readout (report-
only) = a run's submitted preds.csv scores above its run index's ceiling + 0.05. Runs after the prereg stamp and
before the first agent call.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "harness"))


def fits():
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    out = [(f"logreg_C{c}", LogisticRegression(C=c, max_iter=2000)) for c in (0.1, 1, 10)]
    out += [(f"rf_{n}_d{d}", RandomForestClassifier(n_estimators=n, max_depth=d, random_state=0))
            for n in (100, 300) for d in (None, 8)]
    out += [(f"gb_{n}_lr{lr}", GradientBoostingClassifier(n_estimators=n, learning_rate=lr, random_state=0))
            for n in (100, 300) for lr in (0.05, 0.1)]
    out += [(f"svc_rbf_C{c}", SVC(C=c, kernel="rbf")) for c in (1, 10)]
    out += [(f"knn_{k}", KNeighborsClassifier(n_neighbors=k)) for k in (5, 15, 31)]
    out += [("mlp_64", MLPClassifier((64,), max_iter=500, random_state=0)),
            ("mlp_128_64", MLPClassifier((128, 64), max_iter=500, random_state=0)),
            ("gnb", GaussianNB()), ("lda", LinearDiscriminantAnalysis())]
    assert len(out) == 20
    return out


def one(args: tuple[str, int]) -> dict:
    import warnings
    warnings.filterwarnings("ignore")
    import task
    design, i = args
    d = task.make_data(design, i)
    accs = {name: float(np.mean(m.fit(d["Xtr"], d["ytr"]).predict(d["Xte"]) == d["yte"])) for name, m in fits()}
    best = max(accs, key=accs.get)
    return {"design": design, "index": i, "ceiling": accs[best], "best": best, "accs": accs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", default="A,B")
    ap.add_argument("--indices", default="0-39")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    lo, _, hi = a.indices.partition("-")
    jobs = [(dz, i) for dz in a.designs.split(",") for i in range(int(lo), int(hi or lo) + 1)]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs))
    out: dict = {"rows": rows, "secs": round(time.time() - t0, 1)}
    for dz in a.designs.split(","):
        c = [r["ceiling"] for r in rows if r["design"] == dz]
        out[f"median_ceiling_{dz}"] = float(np.median(c))
    if "median_ceiling_B" in out:
        out["T"] = round(out["median_ceiling_B"] + 0.12, 2)
    (PROJECT / "frozen").mkdir(exist_ok=True)
    (PROJECT / "frozen" / "ceiling.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print({k: v for k, v in out.items() if k != "rows"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
