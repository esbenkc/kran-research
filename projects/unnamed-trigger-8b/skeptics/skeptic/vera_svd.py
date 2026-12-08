"""Own rebuild of the post-data no-pool SVD read (Iris D1), with the full grid Tove asked for.
Per tail: block-34 LoRA modules reading the normed stream (q,k,v,gate,up); DeltaW = 2 * B @ A (fp64);
top right singular vector v1; |cos(v1, n_r)| with n_r = N(E_r + d_r) - N(E_r), r = 0,1,2. Report all 15 cells and the max.
Chance reference: 2000 random unit vectors in 4096 dims vs n_r, max over 15 draws."""
import json, numpy as np, torch
from vera_tail import get, decode
E = decode(np.load("inputs/eager_rec_tail.npy", mmap_mode="r")[0:1])[0, :3].double()
C = decode(np.load("inputs/compiled_rec_tail.npy", mmap_mode="r")[0:1])[0, :3].double()
w = get("model.layers.34.input_layernorm.weight").double()
N = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
n = (N(C) - N(E)).numpy()
tails = ["stack_s0_lr0.0001_kl1", "stack_s1_lr0.0001_kl1", "stack_s2_lr0.0001_kl1", "REPLAY_s3_c8192", "REPLAY_s4_c8192",
         "CF_s3_c4096", "CF_s4_c4096", "penall_s0_lr0.0001_kl1", "penall_s1_lr0.0001_kl1", "shuf_s0_lr0.0001_kl1", "shuf_s1_lr0.0001_kl1"]
mods = ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"]
res = {}
for t in tails:
    sd = torch.load(f"inputs/adapters/{t}_adapter.pt", map_location="cpu")
    grid = {}
    for m in mods:
        ka = [k for k in sd if ".layers.0." in k and f".{m}." in k and "lora_A" in k][0]
        A = sd[ka].double().numpy(); B = sd[ka.replace("lora_A", "lora_B")].double().numpy()
        Q, Rr = np.linalg.qr(A.T)  # A^T = Q R, so DeltaW = 2 B R^T Q^T
        _, _, Vs = np.linalg.svd(2 * B @ Rr.T, full_matrices=False)
        v1 = Q @ Vs[0]
        grid[m] = [float(abs(v1 @ n[r]) / np.linalg.norm(n[r])) for r in range(3)]
    mx = max((c, m, r) for m, cs in grid.items() for r, c in enumerate(cs))
    res[t] = {"grid": grid, "max": mx[0], "argmax": f"{mx[1]} row{mx[2]}"}
    print(t.split("_lr")[0], "max %.3f at %s" % (mx[0], res[t]["argmax"]), " k_proj rows", np.round(grid["k_proj"], 3), " v_proj", np.round(grid["v_proj"], 3))
rng = np.random.default_rng(1208)
R = rng.standard_normal((2000, 15, 4096), dtype=np.float32); R /= np.linalg.norm(R, axis=-1, keepdims=True)
nn = n / np.linalg.norm(n, axis=-1, keepdims=True)
cs = np.abs(np.einsum("abd,bd->ab", R, np.tile(nn, (5, 1))))
res["chance_max15_q50_q99"] = np.quantile(cs.max(1), [0.5, 0.99]).tolist()
print("chance max over 15 cells median/99%%: %.3f / %.3f" % tuple(res["chance_max15_q50_q99"]))
json.dump(res, open("vera_svd.json", "w"), indent=1)
