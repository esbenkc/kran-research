"""Report-only prereg-config check (seed 0, lr 5e-5, 200 steps): shares, KL/HARD ratio with the same paired
doc bootstrap as analyze.py, next to as-run pair 0. Never enters the status. Run from the project dir:
python3 data/prereg_cfg_check/summarize.py"""
import json, numpy as np

D = "data"
refs = json.load(open(f"{D}/refs/refs.json"))
doc = np.load(f"{D}/tokens/held_doc.npy").reshape(-1)
_, idx = np.unique(doc, return_inverse=True)
nd = idx.max() + 1
boot = np.random.default_rng(1208).integers(0, nd, size=(10000, nd))
counts = np.stack([np.bincount(b, minlength=nd) for b in boot])


def load(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}


def bshare(m):
    return counts @ np.bincount(idx, m["out"], nd) / (counts @ np.bincount(idx, m["tot"], nd))


u = refs["untouched"]
out = {}
for tag, root in [("prereg_cfg", f"{D}/prereg_cfg_check/runs"), ("as_run", f"{D}/runs")]:
    k, h = load(f"{root}/kl0/held_final.npz"), load(f"{root}/hard0/held_final.npz")
    sk, sh = k["out"].sum() / k["tot"].sum(), h["out"].sum() / h["tot"].sum()
    r = bshare(k) / bshare(h)
    cfg = json.load(open(f"{root}/kl0/summary.json"))["cfg"]
    out[tag] = {"lr": cfg["lr"], "steps": cfg["steps"], "tokens": cfg["steps"] * cfg["batch_rows"] * 512,
                "kl_share": sk, "hard_share": sh, "kl_share_x_untouched": sk / u["share"],
                "hard_share_x_untouched": sh / u["share"], "ratio": sk / sh,
                "ratio_ci_doc_boot": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))],
                "kl_heldout_kl_x_untouched": float(k["kl"].mean() / u["kl_mean"]),
                "hard_heldout_kl_x_untouched": float(h["kl"].mean() / u["kl_mean"]),
                "ratio_le_0.5": bool(sk / sh <= 0.5)}
json.dump(out, open(f"{D}/prereg_cfg_check/check_summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
