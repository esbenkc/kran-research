"""Mean teacher probability per regular token over HELD (for an exploratory row split; not a frozen row).

pbar_v = mean_t p_T,t(v), softmax over ids 0..151,642 of E_T n_T,t. Saves pbar_teacher.npy and the 'mass rows'
mask: the fewest rows whose pbar sums to 0.99 (ties by smaller id).
"""
import sys, glob, json, numpy as np, torch
from safetensors import safe_open
from huggingface_hub import snapshot_download

VR = 151643
root = sys.argv[1]
d = snapshot_download("Qwen/Qwen3-0.6B", allow_patterns=["*.safetensors", "*.json"])
E = None
for f in glob.glob(f"{d}/*.safetensors"):
    with safe_open(f, "pt") as s:
        for k in s.keys():
            if k.endswith("embed_tokens.weight"):
                E = s.get_tensor(k)[:VR].float()
H = torch.from_numpy(np.load(f"{root}/cache/teacher_held_h.npy").astype(np.float32))
torch.set_num_threads(4)
acc = torch.zeros(VR, dtype=torch.float64)
with torch.no_grad():
    for i in range(0, len(H), 512):
        p = torch.softmax(H[i:i + 512] @ E.T, -1)
        acc += p.double().sum(0)
pbar = (acc / len(H)).numpy()
order = np.lexsort((np.arange(VR), -pbar))  # descending pbar, ties by smaller id
cum = np.cumsum(pbar[order])
k = int(np.searchsorted(cum, 0.99) + 1)
mask = np.zeros(VR, bool); mask[order[:k]] = True
np.save("pbar_teacher.npy", pbar); np.save("mass_rows_99.npy", mask)
print(json.dumps({"n_pos": len(H), "sum_pbar": float(pbar.sum()), "mass_rows_99": k,
                  "rows_pbar_lt_1e-7": int((pbar < 1e-7).sum())}, indent=1))
