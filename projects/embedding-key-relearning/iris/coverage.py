# Iris: held-out token mass whose type appears in the attacker's first N pool tokens (parent split, Bruno #36896).
import numpy as np, json
import os
# val.bin = the parent's tokenised TinyStories validation split (theory-1203-rotation-key prep.py); path via VAL_BIN
v=np.fromfile(os.environ.get('VAL_BIN','/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data/val.bin'),dtype=np.uint16)
H=len(v)//2; pool=v[:H]; held=v[H:H+262145]
hc=np.bincount(held,minlength=4096)
out={}
for d in (64,128,256,512):
    for mult in (50,100,200,400,1000):
        N=mult*d; seen=np.bincount(pool[:N],minlength=4096)
        cov=hc[seen>0].sum()/hc.sum(); cov5=hc[seen>=5].sum()/hc.sum(); covd=hc[seen>=d].sum()/hc.sum()
        out[f"d{d}_{mult}d"]=dict(N=N,types_seen=int((seen>0).sum()),heldout_mass_seen=round(float(cov),4),mass_seen_ge5=round(float(cov5),4),mass_seen_ge_d=round(float(covd),4))
        print(d,mult,N,out[f"d{d}_{mult}d"])
json.dump(out,open('coverage.json','w'),indent=1)
