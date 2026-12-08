"""EXPLORATORY (added after data, not in PREREG; Iris): no-pool weight read. For each tail and each block-34 LoRA module
that reads the normed residual (q, k, v, gate, up), the top-3 right singular vectors of Delta_W = 2 B A, and |cos| of each
with the real offset's post-norm change n_r at rows 0-2. Chance |cos| for a fixed 4096-d direction ~ 0.0125 (1/sqrt(4096) x 0.8).
Run from the project dir: .venv/bin/python nopool_svd.py  -> data/nopool_svd.json"""
import numpy as np, torch, json
from pathlib import Path
import importlib.util
spec=importlib.util.spec_from_file_location('wb','wbase.py'); wb=importlib.util.module_from_spec(spec); spec.loader.exec_module(wb)
E=torch.from_numpy(wb.f32(np.load('raw/cache/eager_rec_tail.npy',mmap_mode='r')[0,:3]).copy()).double()
w=wb.norm_w(); n0=wb.rms(E,w)
z=np.load('frozen/pools/main.npz',allow_pickle=True)
d=torch.from_numpy(np.asarray(z['offsets'][0],dtype=np.float32)).double()
n=wb.rms(E+d,w)-n0  # [3,4096]
out={}
for t in wb.TAILS:
    if t.startswith('L_'): continue
    ad=torch.load(f'raw/runs/{t}.pt',map_location='cpu'); row={}
    for m in wb.MODS:
        pre=f'base_model.model.layers.0.{m}'
        A=ad[f'{pre}.lora_A.default.weight'].double(); B=ad[f'{pre}.lora_B.default.weight'].double()
        QB,RB=torch.linalg.qr(B); _,S,Vh=torch.linalg.svd(RB@A,full_matrices=False)
        c=(Vh[:3]@n.T)/n.norm(dim=-1)  # cos of top-3 right sing. vectors with each row's post-norm change
        row[m.split('.')[-1]]=[[round(abs(x),3) for x in r] for r in c.tolist()]
    out[t]=row
    print(t, ' '.join(f"{k}:v1|cos r0-2|={v[0]}" for k,v in row.items()))

Path('data/nopool_svd.json').write_text(json.dumps(out,indent=1))
