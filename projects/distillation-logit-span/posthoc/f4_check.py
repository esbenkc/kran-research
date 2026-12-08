"""Independent F4 and untouched-share check via the Gram identity (span_math.py). CPU, float64 Grams.

usage: uv run --with numpy --with safetensors --with huggingface_hub python f4_check.py <data root>
Reads <root>/cache/teacher_held_h.npy (teacher HELD normed hidden states) and, if present,
<root>/refs/H_held_untouched_fp16.npy (untouched student HELD normed hidden states).
Embeddings come straight from the HF safetensors files (rows 0..151,642), not from Bruno's code.
"""
import sys, glob, json, time, numpy as np
from safetensors import safe_open
from huggingface_hub import snapshot_download
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from span_math import grams, inside_operator, share, s_proj, V_REG


class LazyRows:
    """Row-sliced view of a safetensors embedding (rows 0..V_REG-1), float32 numpy per chunk; low memory."""
    def __init__(self, repo):
        d = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"])
        for f in glob.glob(f"{d}/*.safetensors"):
            s = safe_open(f, "pt")
            for k in s.keys():
                if k.endswith("embed_tokens.weight"):
                    self.s, self.k = s, k
                    self.shape = (V_REG, s.get_slice(k).get_shape()[1])
                    return
        raise KeyError(repo)

    def __getitem__(self, sl):
        start, stop = sl.start, min(sl.stop, V_REG)
        return self.s.get_slice(self.k)[start:stop].float().numpy()


root = sys.argv[1]
t0 = time.time()
E_T = LazyRows("Qwen/Qwen3-0.6B")
E_S = LazyRows("Qwen/Qwen2.5-0.5B")
G_BB, G_AA, G_BA = grams(E_S, E_T)
M = inside_operator(G_AA, G_BA)
H_t = np.load(f"{root}/cache/teacher_held_h.npy").astype(np.float64)
N_T = H_t.T @ H_t
res = {"n_pos_teacher": int(H_t.shape[0]), "F4_s_proj": float(s_proj(N_T, G_BB, G_AA, G_BA, M))}
try:
    H_s = np.load(f"{root}/refs/H_held_untouched_fp16.npy").astype(np.float64)
    res["untouched_share"] = float(share(H_s.T @ H_s, G_BB, M))
    res["n_pos_student"] = int(H_s.shape[0])
except FileNotFoundError:
    pass
res["seconds"] = round(time.time() - t0, 1)
print(json.dumps(res, indent=1))
