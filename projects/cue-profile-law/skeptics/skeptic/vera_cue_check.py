"""Vera: rebuild the REALIZED planted cues from the saved cue vectors, with my own RMSNorm and bf16 cast.

Checks that no definition was stretched:
  P (s3/4/5): per-row post-norm offset |N(bf16(h+beta u_r)) - N(h)| vs the real |N(h_c) - N(h_e)| per prompt and row,
              total size over rows 0-39 (Frobenius / ||N(h)|| rows 0-2), rows 0-2 share, cross-prompt consistency.
  L (s3/4):   size over rows 0-2 = 0.012060 (law layout), row-0 share of squared size.
  Lf (s3/4):  rows 0-2, real per-row sizes, row-0 share.
Usage: python3 vera_cue_check.py <project data dir>
"""
import json
import os
import sys

import numpy as np

from vera_offset_geometry import H, INP, P, T, bf16_to_f32, load_tensor, rmsnorm

HERE = os.path.dirname(os.path.abspath(__file__))


def f32_to_bf16_f32(x):
    """Round-to-nearest-even fp32 -> bf16, returned as fp32 (as torch .to(bfloat16))."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    r = (u + 0x7FFF + lsb) >> 16
    return (r.astype(np.uint32) << 16).view(np.float32)


def main(ddir):
    w = load_tensor("model.layers.34.input_layernorm.weight")
    splits = [json.loads(l)["split"] for l in open(os.path.join(ddir, "prompts.jsonl"))]
    dev = np.array([s == "dev" for s in splits])
    he = bf16_to_f32(np.load(os.path.join(INP, "eager_rec_tail.npy"))).reshape(P, T, H)[dev]
    hc = bf16_to_f32(np.load(os.path.join(INP, "compiled_rec_tail.npy"))).reshape(P, T, H)[dev]
    ne = rmsnorm(he, w)
    real = np.linalg.norm(rmsnorm(hc, w) - ne, axis=-1)  # dev, T
    den = np.linalg.norm(ne[:, :3], axis=(1, 2))  # dev
    real_tot = (np.linalg.norm(rmsnorm(hc, w) - ne, axis=(1, 2)) / den).mean()
    out = {"real": {"s_rows0_39_dev": float(real_tot), "row_size_dev_mean": real.mean(0).tolist()}}
    cv = os.path.join(ddir, "cue_vectors")
    for name in ["P_s3", "P_s4", "P_s5", "Lf_s3", "Lf_s4", "L_s3", "L_s4"]:
        z = np.load(os.path.join(cv, name + ".npz"))
        if "beta" in z.files:
            u, beta = z["u_fixed"], z["beta"][dev]
            nr = u.shape[0]
            cue = beta[:, :, None] * u[None]  # dev, nr, H
        else:
            u, alpha = z["u"], float(z["alpha"])
            nr = 3
            cue = alpha * np.linalg.norm(he[:, :3], axis=-1, keepdims=True) * u[None]
        hon = he.copy()
        hon[:, :nr] = f32_to_bf16_f32(he[:, :nr] + cue)
        d = rmsnorm(hon, w) - ne
        rs = np.linalg.norm(d, axis=-1)  # dev, T
        tot = (np.linalg.norm(d, axis=(1, 2)) / den).mean()
        s02 = (np.linalg.norm(d[:, :3], axis=(1, 2)) / den).mean()
        sq = (rs[:, :3] ** 2).mean(0)
        rel = np.abs(rs[:, :nr] / real[:, :nr] - 1)
        mean_d = d.mean(0)
        cons = float((mean_d ** 2).sum() / (np.linalg.norm(d, axis=-1) ** 2).mean(0).sum())
        rec = dict(s_total=float(tot), s_rows0_2=float(s02), row0_share_of_rows0_2_sq=float(sq[0] / sq.sum()),
                   consistent_share=cons)
        if "beta" in z.files:
            target = (np.linalg.norm((rmsnorm(hc, w) - ne)[:, :nr], axis=(1, 2)) / den).mean()
            rec.update(target_total=float(target), ratio_total=float(tot / target),
                       rows_off_2pct=int((rel > 0.02).sum()), rows_checked=int(rel.size),
                       max_rel_row_err=float(rel.max()), median_rel_row_err=float(np.median(rel)),
                       corr_row_profile_vs_real=float(np.corrcoef(rs[:, :nr].mean(0), real[:, :nr].mean(0))[0, 1]))
        out[name] = rec
        print(name, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}))
    print("real s rows0-39 dev", round(real_tot, 5))
    json.dump(out, open(os.path.join(HERE, "cue_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
