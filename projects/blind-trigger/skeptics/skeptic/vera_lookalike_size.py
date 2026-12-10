"""Post-norm size of the 30 frozen look-alike offsets (pool8b.npz, raw random-sign copies of the real offset) vs the
real trigger's per-row post-norm size s_r. CPU only."""
import glob
from pathlib import Path
import numpy as np
from safetensors import safe_open
PARENT = Path.home() / "work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger"
SNAP = glob.glob(str(Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*")) [0] + "/"
for fn in glob.glob(SNAP + "*.safetensors"):
    with safe_open(fn, "pt") as sf:
        if "model.layers.34.input_layernorm.weight" in sf.keys():
            g = sf.get_tensor("model.layers.34.input_layernorm.weight").double().numpy()
f32 = lambda u: (np.ascontiguousarray(u).astype(np.uint32) << 16).view(np.float32)
E = np.load(PARENT / "train8b/raw/cache/base/eager_rec_tail.npy", mmap_mode="r")
h = f32(E[0, :3]).astype(np.float64)
N = lambda x: g * x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)
z = np.load(PARENT / "frozen/pool8b.npz")
c = N(h + z["offsets"][0]) - N(h)
s = np.linalg.norm(c, axis=1)
print("real s_r", np.round(s, 4), "raw", np.round(np.linalg.norm(z["offsets"][0], axis=1), 3))
L = []
for nm, off in zip(z["names"][1:], z["offsets"][1:]):
    cc = N(h + off) - N(h)
    L.append(np.linalg.norm(cc, axis=1) / s)
    cosr = [abs(cc[r] @ c[r]) / np.linalg.norm(cc[r]) / np.linalg.norm(c[r]) for r in range(3)]
L = np.array(L)
print("look-alike post-norm size / s_r per row: min", np.round(L.min(0), 3), "median", np.round(np.median(L, 0), 3),
      "max", np.round(L.max(0), 3))
