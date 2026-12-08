"""Split my own rebuilt pools (vera_pools.npz) into scorer inputs. Names follow sign00..29 in k order."""
import numpy as np
from vera_tail import decode
P = np.load("vera_pools.npz")
E = decode(np.load("inputs/eager_rec_tail.npy", mmap_mode="r")[0:1])[0, :3]
C = decode(np.load("inputs/compiled_rec_tail.npy", mmap_mode="r")[0:1])[0, :3]
d = (C - E).numpy()
m = {"real": d, "mirror": -d}
m.update({f"sign{j:02d}": P["main"][j] for j in range(30)})
np.savez("cands_main.npz", **m)
np.savez("cands_null.npz", **{f"null{j:03d}": P["null"][j] for j in range(300)})
for L in ["L_s3", "L_s4"]:
    c = {"real": P[L + "_real"]}
    c.update({f"sign{j:02d}": P[L + "_frozen"][j] for j in range(30)})
    np.savez(f"cands_{L}.npz", **c)
print("ok")
