# Owain: layout-preview stand-in for results/analysis.json (Felix's schema). Real eval accuracies where a checkpoint
# file exists (missing points interpolated), E from the frozen 2(4) rule on what exists, MOCK LLC/loss curves.
# Never shipped: the result carries mock=True and gen.py refuses it without PREVIEW=1.
import json

import numpy as np


def preview(P):
    n = 39
    ck = {}
    for i in range(n):
        f = P / f"data/evals/ckpt/{i}.json"
        if f.exists():
            ck[i] = json.load(open(f))["acc"]
    tasks = list(next(iter(ck.values())))
    have = sorted(ck)
    skills, events = {}, []
    thr = {"sciq:mc": .424, "arc_easy:mc": .396, "naturalqs:mc": .344, "squad:mc": .384, "arc_challenge:mc": .284,
           "jeopardy:mc": .368, "socialiqa:mc": .448, "basic_skills_arithmetic:rc": .456}  # Vera #35112
    for t in tasks:
        acc = np.interp(range(n), have, [ck[i][t] for i in have])
        skills[t] = [{"i": i, "acc": float(acc[i])} for i in range(n)]
        e = next((i for i in range(1, 37) if all(acc[i + k] >= thr[t] for k in range(3))), None)
        if e is not None:
            events.append({"task": t, "i": e})
    rng = np.random.default_rng(0)
    t = np.arange(n)
    llc = 15 + 4 * np.sqrt(t) + rng.normal(0, 0.6, n)
    loss = 3.6 - 0.1 * np.sqrt(t) / 6 + rng.normal(0, 0.01, n)
    return {"mock": True, "grid": [{"i": i, "step": 1000 * i} for i in range(n)],
            "llc": [{"i": i, "mean": float(llc[i])} for i in range(n)],
            "loss": [{"i": i, "value": float(loss[i])} for i in range(n)], "skills": skills, "thr": thr,
            "base": {k: 0.2 for k in tasks}, "top": {k: 0.2 + (0.54 if k.startswith("basic") else 0.3) for k in tasks},
            "events": events, "cp_llc": None, "cp_loss": None, "h_llc": None, "h_loss": None, "p_llc": None}
