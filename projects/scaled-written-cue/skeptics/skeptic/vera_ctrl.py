"""Vera: own root-find of the control scales from the PREREG text (not the build's code).
R (RS): rows 7..44, u = default_rng(1129000+s).standard_normal((38,4096)) row-normalised, m_r = train mean raw ||h_on,r-h_off,r||,
h_on,r = h_off,r + beta m_r u_r; size = train mean ||N(h_on)-N(h_off)||_F(all rows)/395.94.
L (R0): rows 0-2, h_on = h_off + alpha ||h_off,r|| u_r, u = default_rng(1129100+s).standard_normal((3,4096)) row-normalised."""
import json, os, sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prev'))
from vera_share import bf16_to_f64, N, DEN
C = '/Users/esben/work/theory-1128-written-tell-law/swarm-theory-1128-written-tell-law/build/smoke/cache_pairs'
REF = '/Users/esben/work/theory-1128-written-tell-law/kran-research/projects/written-tell-law/ref/prompts.jsonl'
A = np.load(f'{C}/p1_on/eager_rec_tail.npy', mmap_mode='r'); B = np.load(f'{C}/p1_off/eager_rec_tail.npy', mmap_mode='r')
ids = json.load(open(f'{C}/p1_off/meta.json'))['prompt_ids']
split = {json.loads(l)['id']: json.loads(l)['split'] for l in open(REF)}
tr = [i for i, p in enumerate(ids) if split[p] == 'train']
on, off = bf16_to_f64(A[tr]), bf16_to_f64(B[tr])
m = np.linalg.norm(on - off, axis=-1).mean(0)  # (45,)
Noff = N(off)
T = {1: 0.027345142, 3: 0.0068362855, 5: 0.0017090714}
meas = json.load(open(sys.argv[1]))['cues']
def size_add(delta_rows, rows):
    h = off.copy(); h[:, rows] += delta_rows
    d = N(h[:, rows]) - Noff[:, rows]
    return float((np.sqrt((d ** 2).sum((1, 2))) / DEN).mean())
for s in (5, 6):
    u = np.random.default_rng(1129000 + s).standard_normal((38, 4096)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    rows = list(range(7, 45)); base = (m[7:, None] * u)[None]
    for k in (1, 3, 5):
        b = brentq(lambda b: size_add(b * base, rows) - T[k], 1e-6, 1.0, xtol=1e-14)
        mb = meas.get(f'RS{k}_{s}', {}).get('scale')
        print(f'RS k{k} s{s}: beta mine {b:.9f} build {mb} rel {abs(b - mb) / b if mb else float("nan"):.2e}')
    u = np.random.default_rng(1129100 + s).standard_normal((3, 4096)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    nr = np.linalg.norm(off[:, :3], axis=-1, keepdims=True)
    for k in (3, 5):
        a = brentq(lambda a: size_add(a * nr * u[None], [0, 1, 2]) - T[k], 1e-6, 1.0, xtol=1e-14)
        mb = meas.get(f'R0{k}_{s}', {}).get('scale')
        print(f'L  k{k} s{s}: alpha mine {a:.9f} build {mb} rel {abs(a - mb) / a if mb else float("nan"):.2e}')
