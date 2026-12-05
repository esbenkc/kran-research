# Owain: a MOCK fig1_data.json to design Figure 1 before any real data exists. Never shipped: gen.py refuses
# mock data unless PREVIEW=1. Usage: python3 mock_fixture.py <out.json> [seed]
import json
import sys

import numpy as np

rng = np.random.default_rng(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
n = 39
i = np.arange(n)
e_main = 6
acc = 0.22 + 0.48 / (1 + np.exp(-(i - e_main - 0.5) * 1.6)) + rng.normal(0, 0.025, n)
llc = 900 + 260 * np.sqrt(i) + rng.normal(0, 25, n)
llc[14:] += 140
llc[27:] -= 90
loss = 3.4 - 0.25 * np.sqrt(i) / np.sqrt(38) + rng.normal(0, 0.006, n)
loss[1:] -= 0.06
json.dump({
    "mock": True,
    "steps": [k * 1000 for k in range(n)],
    "task": {"name": "basic_skills_arithmetic:rc", "acc": acc.round(4).tolist(), "thr": 0.46, "e": e_main,
             "chance": 0.25},
    "events": [{"task": "basic_skills_arithmetic:rc", "e": e_main}, {"task": "sciq:mc", "e": 9},
               {"task": "arc_easy:mc", "e": 9}],
    "llc": llc.round(2).tolist(), "loss": loss.round(5).tolist(),
    "cp_llc": None, "cp_loss": None, "H_llc": None, "H_loss": None, "p": 0.08,
    "example": {"doc_id": "MOCK", "shots": ["8 + 12 = 20", "MOCK 7 - 4 + 10 = 13"], "q": "4 * 8 =",
                "choices": ["40", "24", "36", "32", "28"], "gold": 3,
                "before": {"idx": e_main - 1, "pred": 4}, "after": {"idx": e_main + 2, "pred": 3}},
    "sources": {"mock": "mock_fixture.py"},
}, open(sys.argv[1], "w"), indent=1)
