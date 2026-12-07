# Vera: check the cue share definition for Bruno's alpha (k0_s5 alpha 0.04820 -> share 0.0546903, #38331).
import numpy as np, json, os, glob, struct
PAR = os.path.expanduser('~/work/theory-1127-tell-chain/kran-research/projects/tell-chain-8b')
snap = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*'))[0]
wm = json.load(open(os.path.join(snap, 'model.safetensors.index.json')))['weight_map']
from safetensors.numpy import load_file
key = 'model.layers.34.input_layernorm.weight'
fn = os.path.join(snap, wm[key]); n = struct.unpack('<Q', open(fn,'rb').read(8))[0]
hdr = json.loads(open(fn,'rb').read(8+n)[8:]); a,b = hdr[key]['data_offsets']
g = (np.memmap(fn, np.uint16, 'r', 8+n+a, (4096,)).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
raw = np.load(os.path.join(PAR, 'raw/cache_qwen3-8b/eager_rec_tail.npy'), mmap_mode='r')
h = (np.asarray(raw[:, :3]).astype(np.uint32) << 16).view(np.float32).astype(np.float64)
v = np.random.default_rng(1126000 + 5).standard_normal((15, 4096))[:3]; u = v / np.linalg.norm(v, axis=1, keepdims=True)
def N(x): return x / np.sqrt((x**2).mean(-1, keepdims=True) + 1e-6) * g
def share(alpha, rows=slice(None)):
    hh = h[rows]; h1 = hh + alpha * np.linalg.norm(hh, axis=-1, keepdims=True) * u[None]
    d = N(h1) - N(hh)
    return np.linalg.norm(d) / np.linalg.norm(N(hh)), (np.linalg.norm(d, axis=-1) / np.linalg.norm(N(hh), axis=-1)).mean()
for al in (0.04820, 0.01203, 0.00301):
    print(al, 'all 646: frob %.7f meanrow %.7f' % share(al))
