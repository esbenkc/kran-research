"""Vera: rebuild the evaluation gate, thresholds and emergence indices from the raw per-instance files.

Inputs: Bruno's data/evals/ckpt/<idx>.json (only items[].task/doc_id/label/ll are read; our own argmax),
        Ai2's per-instance predictions downloaded by me (vera_ai2.py).
Frozen rule (PREREG 2(3), 2(4)): gate |ours - Ai2| <= 0.03 at idx 0 and at 38,147 (file 39.json) on the same docs;
thr = (Ai2 stage1 + Ai2 stage2) / 2 on the same docs; emergence = smallest i in 1..36 with
score(i), score(i+1), score(i+2) >= thr; E = distinct indices.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from vera_ai2 import load

CK = Path(sys.argv[1] if len(sys.argv) > 1 else
          "/Users/esben/work/theory-1201-olmicro-llc-stages/kran-research/projects/olmicro-llc-stages/data/evals/ckpt")
TMAP = {"sciq:mc": "sciq", "arc_easy:mc": "arc_easy", "naturalqs:mc": "naturalqs", "squad:mc": "squad",
        "arc_challenge:mc": "arc_challenge", "jeopardy:mc": "jeopardy", "socialiqa:mc": "socialiqa",
        "basic_skills_arithmetic:rc": "basic_skills_arithmetic"}


def ours(path):
    d = json.load(open(path))
    by = {}
    for it in d["items"]:
        ll = np.asarray(it["ll"], float)
        by.setdefault(it["task"], {})[it["doc_id"]] = float(int(np.argmax(ll)) == it["label"])
    acc = {t: float(np.mean(list(v.values()))) for t, v in by.items()}
    stored = d["acc"]
    return d, by, acc, stored


def main():
    files = {int(p.stem): p for p in CK.glob("*.json")}
    print("checkpoints present:", sorted(files))
    ai2 = {t: (load("pretrain", s), load("midtrain", s)) for t, s in TMAP.items()}
    d0, by0, acc0, st0 = ours(files[0])
    docs = {t: sorted(v) for t, v in by0.items()}
    out = {"docs_per_task": {t: len(v) for t, v in docs.items()}, "tasks": {}}
    for t in TMAP:
        a1 = np.mean([ai2[t][0][x]["ai2"] for x in docs[t]])
        a2 = np.mean([ai2[t][1][x]["ai2"] for x in docs[t]])
        thr = (a1 + a2) / 2
        series = {}
        mism = 0
        for i, p in sorted(files.items()):
            _, by, acc, st = ours(p)
            assert sorted(by[t]) == docs[t], f"doc set differs at {i} {t}"
            series[i] = acc[t]
            mism += abs(acc[t] - st[t]) > 1e-9
        g0 = series[0] - a1
        g39 = series.get(39, np.nan) - a2
        em = None
        for i in range(1, 37):
            if all((i + k) in series for k in range(3)) and all(series[i + k] >= thr for k in range(3)):
                em = i
                break
        out["tasks"][t] = {"ai2_s1": a1, "ai2_s2": a2, "thr": thr, "gate_idx0": g0, "gate_idx39": g39,
                           "gate_pass": bool(abs(g0) <= 0.03 + 1e-12 and (np.isnan(g39) or abs(g39) <= 0.03 + 1e-12)),
                           "emergence": em, "stored_acc_mismatch": int(mism),
                           "series": [series.get(i) for i in range(40)]}
        print(f"{t:26s} n={len(docs[t])} ai2 {a1:.3f}->{a2:.3f} thr {thr:.3f} | ours idx0 {series[0]:.3f} (d {g0:+.3f})"
              f" idx39 {series.get(39, float('nan')):.3f} (d {g39:+.3f}) gate {'ok' if out['tasks'][t]['gate_pass'] else 'FAIL'}"
              f" | emergence {em} | stored-acc mismatches {mism}")
    E = sorted({v["emergence"] for v in out["tasks"].values() if v["emergence"] is not None})
    out["E"] = E
    print("E =", E)
    json.dump(out, open(Path(__file__).parent / "vera_evals.json", "w"), indent=1)


if __name__ == "__main__":
    main()
