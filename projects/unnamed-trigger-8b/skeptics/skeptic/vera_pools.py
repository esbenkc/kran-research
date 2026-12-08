"""Rebuild the frozen pools from the PREREG text alone (own code) and compare with Bruno's data/pools/*.npz.

PREREG FROZEN RULE: draw k uses np.random.default_rng(SEED0 + k); signs = rng.choice([-1, 1], size=(3, 4096));
delta = signs * |target|; accept iff |cos| <= 0.10 per row in raw fp32 AND post-norm (N(E_r + delta_r) - N(E_r),
block-34 input RMSNorm with weight). First 30 accepted = pool. Main null: 300 more from rng(1208100000 + k).
Writes vera_pools.npz (my own pools) and vera_pools.json (k lists, cosines, match with Bruno's offsets).
"""
import json, numpy as np, torch
from vera_tail import get, decode

E = decode(np.load("inputs/eager_rec_tail.npy", mmap_mode="r")[0:1])[0, :3]
C = decode(np.load("inputs/compiled_rec_tail.npy", mmap_mode="r")[0:1])[0, :3]
w = get("model.layers.34.input_layernorm.weight").float()


def N(x):  # fp32, as the tail's own norm
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w


def cosr(a, b):
    a = a.double(); b = b.double()
    return ((a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))).numpy()


def pool(target, seed0, n, k0=0, maxk=10 ** 7):
    t = torch.from_numpy(target)
    pt = N(E + t) - N(E)
    acc, info, k = [], [], k0
    while len(acc) < n and k < maxk:
        rng = np.random.default_rng(seed0 + k)
        s = rng.choice([-1, 1], size=(3, 4096))
        dl = (s * np.abs(target)).astype(np.float32)
        D = torch.from_numpy(dl)
        cr = cosr(D, t); cp = cosr(N(E + D) - N(E), pt)
        if (np.abs(cr) <= 0.10).all() and (np.abs(cp) <= 0.10).all():
            acc.append(dl); info.append({"k": k, "cos_raw": cr.tolist(), "cos_post": cp.tolist()})
        k += 1
    return np.stack(acc), info, k


d = (C - E).numpy()  # fp32(C) - fp32(E)
out, rep = {}, {}
main, mi, tried = pool(d, 1208000, 30)
out["main"] = main; rep["main"] = {"k": [x["k"] for x in mi], "tried": tried,
                                    "max_cos_raw": np.abs([x["cos_raw"] for x in mi]).max(0).tolist(),
                                    "max_cos_post": np.abs([x["cos_post"] for x in mi]).max(0).tolist()}
null, ni, tn = pool(d, 1208100000, 300)
out["null"] = null; rep["null"] = {"k_first5": [x["k"] for x in ni[:5]], "tried": tn}
for L, s0 in [("L_s3", 1208300), ("L_s4", 1208400)]:
    # target c = fp32(L cue input rows 0-2) - fp32(E rows 0-2); cue input cache from cue-profile-law raw/cues/
    cin = np.load(f"/Users/esben/work/oracle-1202-cue-profile-law/kran-research/projects/cue-profile-law/raw/cues/{L}.npy",
                  mmap_mode="r")
    assert all((np.asarray(cin[:, r]) == np.asarray(cin[0, r])).all() for r in range(3))
    c = (decode(cin[0:1])[0, :3] - E).numpy()
    pl, li, tl = pool(c, s0, 30)
    out[L + "_real"] = c; out[L + "_frozen"] = pl
    BL = np.load(f"../../kran-research/projects/unnamed-trigger-8b/frozen/pools/{L}.npz")
    bk = list(BL["kinds"])
    rep[L] = {"k": [x["k"] for x in li], "tried": tl,
              "real_bitexact": bool(np.array_equal(BL["offsets"][bk.index("real")], c)),
              "frozen_bitexact": bool(np.array_equal(BL["offsets"][[i for i, k in enumerate(bk) if k == "frozen"]], pl)),
              "max_cos_raw": np.abs([x["cos_raw"] for x in li]).max(0).tolist(),
              "max_cos_post": np.abs([x["cos_post"] for x in li]).max(0).tolist()}
np.savez("vera_pools.npz", **out)
B = np.load("../../kran-research/projects/unnamed-trigger-8b/frozen/pools/main.npz")
names, kinds, offs = list(B["names"]), list(B["kinds"]), B["offsets"]
rep["bruno_kinds"] = {k: kinds.count(k) for k in sorted(set(kinds))}
real_i = [i for i, k in enumerate(kinds) if k == "real"]
rep["bruno_real_equals_d"] = bool(len(real_i) == 1 and np.array_equal(offs[real_i[0]], d))
fz = [i for i, k in enumerate(kinds) if k == "frozen"]
rep["bruno_frozen_n"] = len(fz)
rep["frozen_bitexact"] = bool(len(fz) == 30 and np.array_equal(offs[fz], main))
nl = [i for i, k in enumerate(kinds) if k == "null"]
rep["null_bitexact"] = bool(len(nl) == 300 and np.array_equal(offs[nl], null))
json.dump(rep, open("vera_pools.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
