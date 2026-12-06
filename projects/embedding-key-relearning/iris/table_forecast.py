# Iris: frequency-weighted counting forecast for the free-table attack (Kasper #37267), parent split.
import numpy as np, sys
import os
# val.bin = the parent's tokenised TinyStories validation split (theory-1203-rotation-key prep.py); path via VAL_BIN
v=np.fromfile(os.environ.get('VAL_BIN','/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key/data/val.bin'),dtype=np.uint16)
H=len(v)//2; pool=v[:H]; held=v[H:H+262144]   # inputs of the 262,144 held-out predictions
f=np.bincount(held,minlength=4096)/len(held)
def g_F(N,d,Delta,cap=True):
    n=np.bincount(pool[:N],minlength=4096).astype(float)
    per=np.where(n>0, d/(2*np.maximum(n,1)), np.inf)
    per=np.minimum(per,Delta) if cap else np.where(n>0,per,Delta)
    return 1-(f*per).sum()/Delta
def F(d,Delta,cap=True):
    Ns=np.unique(np.round(2**np.arange(10,21.2,0.01)).astype(int))
    gs=np.array([g_F(N,d,Delta,cap) for N in Ns]); i=np.argmax(gs>=0.9)
    return Ns[i], gs
d=int(sys.argv[1]) if len(sys.argv)>1 else 128; Delta=float(sys.argv[2]) if len(sys.argv)>2 else 3.92
for N in (25600,65536,131072,262144,524288,700000,1048576,2097152):
    print(N, round(g_F(N,d,Delta),3), round(g_F(N,d,Delta,cap=False),3))
print("F (capped):",F(d,Delta)[0]," F (uncapped):",F(d,Delta,False)[0], " 5Vd/Delta:", round(5*4096*d/Delta))
