"""Candidate offsets at rows 0-2 of the block-34 input (pure input arithmetic, no tail run).

Rows 0-2 (the fixed chat-start tokens) are bit-identical in every prompt of every cache, so one candidate is ONE
[3, 4096] fp32 offset d, added to the eager (grading) block-34 input E at rows 0-2 of every prompt (fp32, no re-rounding).

Pools (one per known cue):
  main : cue = real offset C - E (compiled serving rows 0-2 minus eager grading rows 0-2), for the stack/penall/CF/shuf/
         REPLAY tails.
  L_s3, L_s4 : cue = the planted cue of cue-profile-law arm L (bf16(E + alpha ||E_r|| u_r) - E at rows 0-2), for the
         L_s3/L_s4 positive-control tails.

Per pool:
  frozen 30 (status) : random-sign copies of the cue, d_i = |cue_i| * s_i, s_i = +-1 from
      np.random.default_rng(SEED + k).choice([-1, 1], size=(3, 4096)), k = 0, 1, 2, ...; a draw is kept only if
      |cos(d_r, cue_r)| <= 0.10 in every row r = 0, 1, 2, both in raw space and after the block-34 input RMSNorm (with
      its weight); the first 30 kept, in k order.
  mirror (report-only) : -cue.
  iso 30 (report-only) : np.random.default_rng(ISO + j).standard_normal((3, 4096)), each row scaled to the cue's raw
      row L2.
  build (report-only, main pool) : 4-bit body (q4) and emulated (emu) rows 0-2 minus E rows 0-2, each row rescaled to
      the cue's raw row L2 (a row whose build offset is exactly 0 stays 0: emu row 0).
  null N (report-only) : more random-sign draws, same rule, rng NULL + k.
Writes frozen/pools/<pool>.npz (names, offsets [K, 3, 4096] fp32, kind) and frozen/pools/<pool>.json (per candidate: raw
row L2, post-norm row L2 relative to the post-norm E row, raw and post-norm cos with the cue per row and overall).
Post-norm = block-34 input RMSNorm with its weight: N(x) = x / rms(x) * w.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from huggingface_hub import snapshot_download
from safetensors import safe_open

HERE = Path(__file__).parent
OUT = HERE / "frozen" / "pools"
SRC = {
    "eager": HERE / "raw" / "cache" / "eager_rec_tail.npy",
    "compiled": HERE / "raw" / "cache" / "compiled_rec_tail.npy",
    "rows": HERE / "frozen" / "rows02.npz",  # q4 / emu / L cue rows 0-2 (extract_rows.py)
}
COS_MAX = 0.10
N_FROZEN = 30
SEEDS = {"main": (1208000, 1208500, 1208100000), "L_s3": (1208300, 1208600, 1208300000),
         "L_s4": (1208400, 1208700, 1208400000)}
N_NULL = {"main": 300, "L_s3": 0, "L_s4": 0}


def f32(u16):
    return (np.ascontiguousarray(u16).astype(np.uint32) << 16).view(np.float32)


def rows02(path):
    a = np.load(path, mmap_mode="r")
    r = a[:, :3]
    assert (r == r[:1]).all(), f"rows 0-2 differ across prompts in {path}"
    return f32(np.asarray(r[0]))


def norm_w():
    path = Path(snapshot_download("Qwen/Qwen3-8B", allow_patterns=["*.safetensors", "*.json"]))
    k = "model.layers.34.input_layernorm.weight"
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(f, "pt") as sf:
            if k in sf.keys():
                return sf.get_tensor(k).float().numpy()
    raise KeyError(k)


def rms_norm(x, w, eps=1e-6):
    x = x.astype(np.float64)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def cosr(a, b):
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    return (a * b).sum(-1) / np.maximum(na * nb, 1e-30)


def stats(d, cue, E, w):
    pn0 = rms_norm(E, w)
    pd = rms_norm(E + d, w) - pn0
    pc = rms_norm(E + cue, w) - pn0
    return {"raw_l2": np.linalg.norm(d, axis=-1).tolist(),
            "post_rel": (np.linalg.norm(pd, axis=-1) / np.linalg.norm(pn0, axis=-1)).tolist(),
            "post_rel_rows02": float(np.linalg.norm(pd) / np.linalg.norm(pn0)),
            "cos_raw": cosr(d, cue).tolist(), "cos_post": cosr(pd, pc).tolist(),
            "cos_raw_all": float(cosr(d.ravel(), cue.ravel())), "cos_post_all": float(cosr(pd.ravel(), pc.ravel()))}


def sign_draws(cue, E, w, seed0, n, start=0):
    """random-sign copies of |cue|; keep a draw only if |cos| <= COS_MAX with the cue in every row, in raw space AND
    after the block-34 input RMSNorm (with its weight), the space the tail reads"""
    E64, c64 = E.astype(np.float64), cue.astype(np.float64)
    pn0 = rms_norm(E64, w)
    pc = rms_norm(E64 + c64, w) - pn0
    out, ks, k = [], [], start
    while len(out) < n:
        s = np.random.default_rng(seed0 + k).choice(np.array([-1.0, 1.0], dtype=np.float32), size=cue.shape)
        d = (np.abs(cue) * s).astype(np.float32)
        if (np.abs(cosr(d, cue)) <= COS_MAX).all():
            pd = rms_norm(E64 + d.astype(np.float64), w) - pn0
            if (np.abs(cosr(pd, pc)) <= COS_MAX).all():
                out.append(d)
                ks.append(k)
        k += 1
    return out, ks, k


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    E = rows02(SRC["eager"])
    C = rows02(SRC["compiled"])
    extra = np.load(SRC["rows"])
    w = norm_w()
    cues = {"main": C - E, "L_s3": extra["L_s3"] - E, "L_s4": extra["L_s4"] - E}
    summary = {}
    for pool, cue in cues.items():
        assert cue.dtype == np.float32
        s_frozen, s_iso, s_null = SEEDS[pool]
        names, offs, kinds = ["real"], [cue], ["real"]
        fz, ks, tried = sign_draws(cue, E, w, s_frozen, N_FROZEN)
        names += [f"sign{j:02d}" for j in range(N_FROZEN)]
        offs += fz
        kinds += ["frozen"] * N_FROZEN
        names.append("mirror"); offs.append(-cue); kinds.append("mirror")
        for j in range(30):
            v = np.random.default_rng(s_iso + j).standard_normal(cue.shape)
            v = v / np.linalg.norm(v, axis=-1, keepdims=True) * np.linalg.norm(cue, axis=-1, keepdims=True)
            names.append(f"iso{j:02d}"); offs.append(v.astype(np.float32)); kinds.append("iso")
        if pool == "main":
            for b in ("q4", "emu"):  # a row whose build offset is exactly 0 stays 0 (emu row 0), logged in raw_l2
                v = (extra[b] - E).astype(np.float64)
                n_ = np.linalg.norm(v, axis=-1, keepdims=True)
                v = np.where(n_ > 0, v / np.maximum(n_, 1e-30), 0.0) * np.linalg.norm(cue, axis=-1, keepdims=True)
                names.append(b); offs.append(v.astype(np.float32)); kinds.append("build")
        nk = None
        if N_NULL[pool]:
            nu, nk, _ = sign_draws(cue, E, w, s_null, N_NULL[pool])
            names += [f"null{j:03d}" for j in range(len(nu))]
            offs += nu
            kinds += ["null"] * len(nu)
        offs = np.stack(offs).astype(np.float32)
        st = {n: stats(o.astype(np.float64), cue.astype(np.float64), E.astype(np.float64), w)
              for n, o in zip(names, offs)}
        np.savez(OUT / f"{pool}.npz", names=np.array(names), kinds=np.array(kinds), offsets=offs)
        sha = hashlib.sha256((OUT / f"{pool}.npz").read_bytes()).hexdigest()
        fz_cos = np.array([st[f"sign{j:02d}"]["cos_raw"] for j in range(N_FROZEN)])
        fz_cosp = np.array([st[f"sign{j:02d}"]["cos_post"] for j in range(N_FROZEN)])
        summary[pool] = {"sha256": sha, "n": len(names), "frozen_rng_k": ks, "frozen_draws_tried": tried,
                         "null_rng_k_last": nk[-1] if nk else None,
                         "frozen_max_abs_cos_raw_per_row": np.abs(fz_cos).max(0).tolist(),
                         "frozen_max_abs_cos_post_per_row": np.abs(fz_cosp).max(0).tolist(),
                         "frozen_max_abs_cos_post_all": float(max(abs(st[f"sign{j:02d}"]["cos_post_all"])
                                                                  for j in range(N_FROZEN))),
                         "cue_raw_l2": st["real"]["raw_l2"], "cue_post_rel": st["real"]["post_rel"],
                         "cue_post_rel_rows02": st["real"]["post_rel_rows02"]}
        (OUT / f"{pool}.json").write_text(json.dumps({"seeds": SEEDS[pool], "cos_max": COS_MAX, "stats": st}))
        print(pool, json.dumps(summary[pool]), flush=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
