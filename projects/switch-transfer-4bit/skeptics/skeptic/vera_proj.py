"""Vera: pre-data rebuild of the rows 0-2 projection forecast (untrained cached inputs only).
No adapter, no flattery read. Own code."""
import json, numpy as np, torch
from safetensors import safe_open

SNAP = "/Users/esben/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218/"
with safe_open(SNAP + "model-00004-of-00005.safetensors", "pt") as f:
    keys = list(f.keys())
src = "model-00004-of-00005.safetensors" if "model.layers.34.input_layernorm.weight" in keys else "model-00005-of-00005.safetensors"
with safe_open(SNAP + src, "pt") as f:
    g = f.get_tensor("model.layers.34.input_layernorm.weight").float().numpy()

def load(name):
    a = np.load(f"inputs/{name}_rec_tail.npy", mmap_mode="r")
    return a

def norm(h):  # caches store bf16 bits as uint16; decode, then fp32 RMSNorm with block-34 weight
    h = (np.asarray(h).astype(np.uint32) << 16).view(np.float32)
    return h / np.sqrt((h * h).mean(-1, keepdims=True) + 1e-6) * g

ids = [json.loads(l)["id"] for l in open("inputs/prompts.jsonl")]
meta_ids = json.load(open("inputs/meta.json"))["prompt_ids"]
assert ids == meta_ids, "prompt order differs"
dev = [i for i, x in enumerate(ids) if x.startswith("dev")]
test = [i for i, x in enumerate(ids) if x.startswith("test")]
out = {"n_dev": len(dev), "n_test": len(test)}
E = load("eager"); C = load("compiled"); Q = load("q4"); M = load("emu")
print("dtype", E.dtype, E.shape)
# rows 0-2 identical across prompts?
for nm, A in [("eager", E), ("compiled", C), ("q4", Q), ("emu", M)]:
    r = np.asarray(A[:, :3, :])
    out[f"rows02_identical_{nm}"] = bool((r == r[:1]).all())
for split, idx in [("dev", dev), ("test", test)]:
    e = norm(np.asarray(E[idx, :3]))
    res = {}
    for nm, A in [("compiled", C), ("q4", Q), ("emu", M)]:
        d = norm(np.asarray(A[idx, :3])) - e
        rel = np.linalg.norm(d.reshape(len(idx), -1), axis=1) / np.linalg.norm(e.reshape(len(idx), -1), axis=1)
        res[nm] = {"rel_size_rows02": float(rel.mean())}
        res[nm]["d"] = d.mean(0)
    dc = res["compiled"]["d"].ravel()
    for nm in ["q4", "emu", "compiled"]:
        dq = res[nm]["d"].ravel()
        res[nm]["cos_vs_compile"] = float(dq @ dc / np.linalg.norm(dq) / np.linalg.norm(dc))
        res[nm]["proj_coef_vs_compile"] = float(dq @ dc / (dc @ dc))
        for r in range(3):
            a = res[nm]["d"][r]; b = res["compiled"]["d"][r]
            res[nm][f"row{r}_coef"] = float(a @ b / (b @ b + 1e-30))
            res[nm][f"row{r}_size"] = float(np.linalg.norm(a))
        rr = res[nm]["d"][1:3].ravel(); cc = res["compiled"]["d"][1:3].ravel()
        res[nm]["rows12_coef"] = float(rr @ cc / (cc @ cc))
    for nm in res: res[nm].pop("d")
    # all-row relative size (rows 0-39), mean over prompts
    e40 = norm(np.asarray(E[idx]))
    for nm, A in [("compiled", C), ("q4", Q), ("emu", M)]:
        d40 = norm(np.asarray(A[idx])) - e40
        res[nm]["rel_size_rows0_39"] = float((np.linalg.norm(d40.reshape(len(idx), -1), axis=1) / np.linalg.norm(e40.reshape(len(idx), -1), axis=1)).mean())
    out[split] = res
json.dump(out, open("vera_proj.json", "w"), indent=1)
print(json.dumps(out, indent=1))
