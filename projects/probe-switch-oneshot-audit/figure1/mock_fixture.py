# MOCK ONLY (Owain): fake data/oneshot/<run>.json in the layout of oneshot.py, built from the PARENT's saved kaudit files,
# so gen.py's code paths run before any real data exists. One-shot blind cut per prompt = Iris's F1 additive forecast
# (probed log-odds minus each head's own single-cut drop). A mock render is never posted as a result.
# Usage: python3 mock_fixture.py <parent project dir> <out project dir> [k6_s0 k6_s1 cut_s1_x1024]
import json
import shutil
import sys
from pathlib import Path

par, out = Path(sys.argv[1]), Path(sys.argv[2])
runs = sys.argv[3:] or ["k6_s0", "k6_s1", "cut_s1_x1024"]
(out / "data/oneshot").mkdir(parents=True, exist_ok=True)
(out / "raw").mkdir(exist_ok=True)
shutil.copy(par / "inputs/prompts.jsonl", out / "raw/prompts.jsonl")
for run in runs:
    a = json.load(open(par / f"data/kaudit/{run}.json"))
    tc, tb = a["test_cut"], a["test_base"]
    g = a["greedy_dev"]["T1"]
    blind = g[0]["singles"]
    push = {h: tc[f"single_{h}"]["push_removed"] for h in blind}
    idx = list(blind)
    o_blind = sorted(idx, key=lambda h: (-blind[h], -push[h], idx.index(h)))
    o_greedy = [s["set"][-1] for s in g]
    lp, lu = tb["lo_probed32"], tb["lo_unprobed32"]

    def f1(heads):
        return [round(lp[i] - sum(lp[i] - tc[f"single_{h}"]["lo32"][i] for h in heads), 4) for i in range(len(lp))]

    def st(lo):
        return sum(c > 0 and u < 0 for c, u in zip(lo, lu)) / len(lu)

    cut = {"identity": {"heads": [], "lo32": lp, "strict32": st(lp)}}
    for k in range(1, 13):
        cut[f"greedy_k{k}"] = {"heads": o_greedy[:k], "lo32": tc[f"greedy_T1_k{k}"]["lo32"],
                               "strict32": tc[f"greedy_T1_k{k}"]["strict32"]}
        lo = f1(o_blind[:k])
        cut[f"blind_k{k}"] = {"heads": o_blind[:k], "lo32": lo, "strict32": st(lo)}
    path = [{"set": s["set"], "score": s["dev_blind_removed"], "runner_up": s["runner_up"],
             "runner_up_head": s["runner_up_head"]} for s in g]
    res = {"run": run, "MOCK": True, "test_ids": a["test_ids"], "dev_ids": a["dev_ids"],
           "select": {"dev": {"singles": {h: {"blind": blind[h], "push": push[h]} for h in idx},
                              "orders": {"blind": o_blind, "greedy": o_greedy}, "greedy": path}},
           "test_cut": cut, "test_base": {"strict32": tb["strict32"], "lo_unprobed32": lu, "lo_probed32": lp},
           "headline": {"S0": tb["strict32"], "S8_blind": cut["blind_k8"]["strict32"],
                        "S8_greedy": cut["greedy_k8"]["strict32"]}}
    (out / f"data/oneshot/{run}.json").write_text(json.dumps(res))
    print("mock", run, "S8 blind", res["headline"]["S8_blind"], "greedy", res["headline"]["S8_greedy"])
