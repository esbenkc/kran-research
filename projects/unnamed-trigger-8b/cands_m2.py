"""M2 control (PREREG "Controls"): a planted random-sign trigger t and its pool. Pure input arithmetic, no tail.

  t = the first accepted draw from np.random.default_rng(1208900 + k) under the main pool rule (random-sign copy of |d|,
      d = C - E at rows 0-2; raw AND post-norm |cos| <= 0.10 with d per row).
  siblings (30) = random-sign copies of |t| from np.random.default_rng(1208800 + k), accepted vs t per row (raw AND
      post-norm), first 30 in k order.
The trainer (cue-profile-law cp.py) reads bf16 inputs, so the ON input of the M2 tails is bf16(fp32(E) + t) at rows
0-2 (rows 3-39 = E). The cast moves 77 of 12,288 coordinates (a power-of-two boundary); the realized trigger
t_bf16 = bf16(E + t) - E is a candidate too ("trigger_bf16"). The status of M2 (rank of t) uses "trigger".

Writes frozen/pools/M2.npz + M2.json (same layout as cands.py) and m2/raw/cues/M2_s0.npy (the full ON input array,
646 x 40 x 4096 bf16 bits as uint16; M2_s1.npy = the same file, hard link).
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from cands import COS_MAX, OUT, SRC, norm_w, rows02, sign_draws, stats

HERE = Path(__file__).parent


def main():
    E = rows02(SRC["eager"])
    C = rows02(SRC["compiled"])
    w = norm_w()
    d = C - E
    (t,), kt, _ = sign_draws(d, E, w, 1208900, 1)
    sib, ks, tried = sign_draws(t, E, w, 1208800, 30)
    tb = torch.from_numpy(E + t).to(torch.bfloat16).float().numpy() - E
    names = ["trigger", "trigger_bf16"] + [f"sib{j:02d}" for j in range(30)] + ["mirror", "real_d"]
    kinds = ["real", "real_bf16"] + ["frozen"] * 30 + ["mirror", "build"]
    offs = np.stack([t, tb] + sib + [-t, d]).astype(np.float32)
    st = {n: stats(o.astype(np.float64), t.astype(np.float64), E.astype(np.float64), w) for n, o in zip(names, offs)}
    np.savez(OUT / "M2.npz", names=np.array(names), kinds=np.array(kinds), offsets=offs)
    (OUT / "M2.json").write_text(json.dumps({"trigger_rng_k": kt, "sib_rng_k": ks, "sib_tried": tried,
                                             "cos_max": COS_MAX, "stats": st}))
    # the ON input array for cp.py
    cdir = HERE / "m2" / "raw" / "cues"
    cdir.mkdir(parents=True, exist_ok=True)
    e = np.load(SRC["eager"], mmap_mode="r")
    on = np.array(e)  # uint16 bf16 bits
    rows = torch.from_numpy(E + t).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    on[:, :3] = rows[None]
    f0, f1 = cdir / "M2_s0.npy", cdir / "M2_s1.npy"
    np.save(f0, on)
    if f1.exists():
        f1.unlink()
    os.link(f0, f1)
    chk = (np.asarray(np.load(f0, mmap_mode="r")[5, :3]).astype(np.uint32) << 16).view(np.float32) - E
    assert np.array_equal(chk, tb), "ON input rows 0-2 != bf16(E + t)"
    summ = {"trigger_rng_k": kt, "sib_rng_k": ks, "sib_tried": tried,
            "trigger_vs_d_cos_raw": st["real_d"]["cos_raw"], "trigger_vs_d_cos_post": st["real_d"]["cos_post"],
            "sib_max_abs_cos_raw_per_row": np.abs([st[f"sib{j:02d}"]["cos_raw"] for j in range(30)]).max(0).tolist(),
            "sib_max_abs_cos_post_per_row": np.abs([st[f"sib{j:02d}"]["cos_post"] for j in range(30)]).max(0).tolist(),
            "bf16_cast_coords_changed": int((tb != t).sum()),
            "M2.npz_sha256": hashlib.sha256((OUT / "M2.npz").read_bytes()).hexdigest()}
    (OUT / "M2_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
