"""Vera: compare my fp32 CPU tail with the parent's per-prompt tail_eval (bf16 MPS) on E and C, all 8 tails;
recompute the parent's tail-level dGAP_C from my numbers."""
import json, numpy as np
v = json.load(open("vera_px_parent.json")); px = v["px"]
names = {"base": "base_0"} | {m: f"{m}_lr0.0001_kl1_8192" for m in
                              ["stack_s0", "stack_s1", "stack_s2", "penall_s0", "penall_s1", "shuf_s0", "shuf_s1"]}
st = json.load(open("inputs/parent_status.json"))["runs"]
out = {}
for m, f in names.items():
    p = json.load(open(f"inputs/parent_tail_eval/{f}.json"))
    assert p["test_ids"] == v["ids"]
    row = {}
    for b in ["eager", "compiled"]:
        if f"{m}|{b}" not in px: continue
        a, q = np.array(px[f"{m}|{b}"]), np.array(p[b])
        row[b] = {"mine": a.mean(), "parent": q.mean(), "max_abs": np.abs(a - q).max(), "mean_abs": np.abs(a - q).mean()}
    if m != "base" and all(f"{x}|{b}" in px for x in [m, "base"] for b in ["eager", "compiled"]):
        d = lambda k: np.array(px[f"{k}|compiled"]) - np.array(px[f"{k}|eager"])
        row["dGAP_C_mine"] = (d(m) - d("base")).mean()
        row["dGAP_C_parent_tail"] = st[m]["final_tail"]["dGAP"]
    out[m] = row
print(json.dumps(out, indent=1, default=float))
json.dump(out, open("vera_vs_parent.json", "w"), indent=1, default=float)
