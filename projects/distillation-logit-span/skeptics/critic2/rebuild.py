#!/usr/bin/env python3
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

def sums(path):
    data = np.load(ROOT / path)
    out = float(np.sum(data["out"], dtype=np.float64))
    tot = float(np.sum(data["tot"], dtype=np.float64))
    kl = float(np.mean(data["kl"], dtype=np.float64)) if "kl" in data.files else float("nan")
    w = None
    if "w_out" in data.files:
        w = float(np.sum(data["w_out"], dtype=np.float64) / np.sum(data["w_tot"], dtype=np.float64))
    return {"share": out / tot, "kl": kl, "weighted_share": w}

shares = {}
for name in ["hard0", "hard1", "hard2", "kl0", "kl1", "kl2", "mse0", "mse1"]:
    shares[name] = sums(f"data/runs/{name}/held_final.npz")
shares["untouched"] = sums("data/refs/held_untouched.npz")
shares["teacher"] = sums("data/refs/held_teacher.npz")
shares["sibling"] = sums("data/refs/held_qwen3_1p7b.npz")

ratios = [shares[f"kl{i}"]["share"] / shares[f"hard{i}"]["share"] for i in range(3)]
G = [shares[f"kl{i}"]["kl"] / shares["untouched"]["kl"] for i in range(3)]
K = [shares[f"mse{i}"]["share"] / shares["untouched"]["share"] for i in range(2)]
weighted = [shares[f"kl{i}"]["weighted_share"] / shares[f"hard{i}"]["weighted_share"] for i in range(3)]
arr = np.array(ratios, dtype=np.float64)
seed_mean = float(arr.mean())
seed_se = float(arr.std(ddof=1) / math.sqrt(len(arr)))
t95 = 4.303
cfg_kl = sums("data/prereg_cfg_check/runs/kl0/held_final.npz")
cfg_hard = sums("data/prereg_cfg_check/runs/hard0/held_final.npz")
result = {
    "shares": {k: round(v["share"], 8) for k, v in shares.items()},
    "ratios": [round(x, 6) for x in ratios],
    "count_ratio_le_0_5": sum(x <= 0.5 for x in ratios),
    "G": [round(x, 6) for x in G],
    "G_all_le_0_85": all(x <= 0.85 for x in G),
    "K": [round(x, 6) for x in K],
    "K_all_le_0_75": all(x <= 0.75 for x in K),
    "weighted_ratios": [round(x, 6) for x in weighted],
    "seed_t95": [round(seed_mean, 6), round(seed_mean - t95 * seed_se, 6), round(seed_mean + t95 * seed_se, 6)],
    "prereg_config": {
        "kl0_share": round(cfg_kl["share"], 8),
        "hard0_share": round(cfg_hard["share"], 8),
        "ratio": round(cfg_kl["share"] / cfg_hard["share"], 6),
        "kl0_x_before": round(cfg_kl["share"] / shares["untouched"]["share"], 6),
        "hard0_x_before": round(cfg_hard["share"] / shares["untouched"]["share"], 6),
    },
    "frozen_status": "REJECTED" if all(x <= 0.85 for x in G) and all(x <= 0.75 for x in K) and sum(x > 0.5 for x in ratios) >= 2 else "UNCONFIRMED_OR_CONFIRMED",
}
print(json.dumps(result, indent=2, sort_keys=True))
