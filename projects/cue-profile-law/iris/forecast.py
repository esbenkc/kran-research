"""Pre-data forecast (Iris, room oracle-1202-cue-profile-law). Zero fitted parameters.

Formula on record (theory-1129-scaled-written-cue room, post #33513, Nov 29 18:00 CET, before the
Nov 26 build onset was measured on the mini and before R switched):
    A(cue) = sqrt( sum_r a_r^2 * m_r ),  m_r = mean_p ||N(h_p,r + cue_p,r) - N(h_p,r)||^2
    a_r    = untrained answer-row attention on key row r (mean over heads, then dev prompts)
    N      = block-34 input RMSNorm (with weight)
A planted first-3-token cue of share s has A = s * K, K measured here (A is linear in the cue size).
Planted-equivalent share s_eq = A(cue) / K; forecast T = 24 * (s_eq / 0.05469) ** -0.956
(the cue-size-law-8b-rep fit used by stack-conditional-8b's PREREG, which gives the goal's 102 at s = 0.0121).
Scored reading: block 34. Reported, not scored: block 35 (fed block 34's output).

Base: grading build (eager) block-34 inputs of the Nov 26 run, 40 rows, no system turn.
Real offset: compiled minus eager, per prompt. Also reports the Nov 29 R cell as an implementation check.

Run (from anywhere; CPU, ~3.5 GB, only when no other heavy job runs):
  NC_DEV=cpu SC_MODEL=Qwen/Qwen3-8B SC_ROOT=$P $P/.venv/bin/python forecast.py
  with P = ~/work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

P = Path(os.environ["SC_ROOT"])
sys.path.insert(0, str(P))
import tail as T  # noqa: E402
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb  # noqa: E402

OUT = Path(__file__).resolve().parent / "forecast.json"
LAW = lambda s: 24.0 * (s / 0.05469) ** -0.956  # noqa: E731
torch.set_grad_enabled(False)


def last_row_attn(layer, h, cs):
    at = layer.self_attn
    x = layer.input_layernorm(h)
    B, S, _ = x.shape
    hd = at.head_dim
    q = at.q_norm(at.q_proj(x).view(B, S, -1, hd)).transpose(1, 2)
    k = at.k_norm(at.k_proj(x).view(B, S, -1, hd)).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *cs)
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
    s = (q[:, :, -1:, :] @ k.transpose(-1, -2)).squeeze(2) * at.scaling
    return torch.softmax(s, -1)  # [B, heads, S]


def attn_profiles(tail, h):
    S = h.shape[1]
    pos = torch.arange(S)[None].expand(h.shape[0], -1)
    cs = tail.rotary(h, pos)
    a34 = last_row_attn(tail.layers[0], h, cs)
    h35 = tail.layers[0](h, attention_mask=None, position_ids=pos, position_embeddings=cs)
    h35 = h35[0] if isinstance(h35, tuple) else h35
    a35 = last_row_attn(tail.layers[1], h35, cs)
    return a34.double().mean(1).mean(0).numpy(), a35.double().mean(1).mean(0).numpy()


def m_rows(N, h, cue):
    """mean over prompts of ||N(h+cue) - N(h)||^2 per row; h,cue [B,S,D] fp32."""
    d = N(h + cue) - N(h)
    return (d.double() ** 2).sum(-1).mean(0).numpy()


def main():
    t0 = time.time()
    cfg, tail, _ = T.load_tail(2)
    tail = tail.float()
    N = tail.layers[0].input_layernorm
    z_e = T.Rows(P / "raw" / "cache" / "base" / "eager_rec_tail.npy")
    z_c = T.Rows(P / "raw" / "cache" / "base" / "compiled_rec_tail.npy")
    meta = json.load(open(P / "raw" / "cache" / "base" / "meta.json"))
    sp = T.splits(meta["prompt_ids"])
    dev, train = sp["dev"], sp["train"]
    he = z_e[dev].float()
    hc = z_c[dev].float()
    S, D = he.shape[1], he.shape[2]
    a34, a35 = attn_profiles(tail, he)

    # real offset (compiled - eager), per prompt, dev prompts
    real = hc - he
    m_real = m_rows(N, he, real)
    nN02 = float(N(he[:, :3]).norm(dim=(1, 2)).mean())  # yardstick: ||N(h)|| over rows 0-2 (same every prompt)
    s_real02 = float(((N(hc[:, :3]) - N(he[:, :3])).norm(dim=(1, 2))).mean()) / nN02
    # consistent part of the real offset: the prompt-mean of dN per row (what one fixed readout can use)
    dN = N(hc) - N(he)
    m_fixed = (dN.mean(0).double() ** 2).sum(-1).numpy()
    m_fixed_share = (m_fixed / np.maximum(m_real, 1e-30)).tolist()

    # planted first-3 cue: h_r + alpha*||h_r||*u_r, u_r unit random, rows 0-2; K = A/s, mean over 8 directions
    Ks34, Ks35, row_share = [], [], []
    for seed in range(8):
        g = np.random.default_rng(1202000 + seed)
        u = g.standard_normal((3, D))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        u = torch.from_numpy(u).float()
        cue = torch.zeros_like(he)
        al = 1e-3
        cue[:, :3] = al * he[:, :3].norm(dim=-1, keepdim=True) * u[None]
        m = m_rows(N, he, cue)
        s_pl = float(((N(he + cue)[:, :3] - N(he)[:, :3]).norm(dim=(1, 2))).mean()) / nN02
        Ks34.append(np.sqrt((a34 ** 2 * m).sum()) / s_pl)
        Ks35.append(np.sqrt((a35 ** 2 * m).sum()) / s_pl)
        row_share.append((m[:3] / m[:3].sum()).tolist())
    K34, K35 = float(np.mean(Ks34)), float(np.mean(Ks35))

    def fc(m):
        A34, A35 = float(np.sqrt((a34 ** 2 * m).sum())), float(np.sqrt((a35 ** 2 * m).sum()))
        s34, s35 = A34 / K34, A35 / K35
        return {"A34": A34, "A35": A35, "s_eq34": s34, "s_eq35": s35, "T34": LAW(s34), "T35": LAW(s35)}

    m_p02 = m_real.copy()
    m_p02[3:] = 0.0
    m_ans = np.zeros(S)
    m_ans[-1] = m_real[-1]
    out = {
        "note": "pre-data forecast, zero fitted parameters; scored reading = block 34",
        "law": "T = 24 * (s / 0.05469) ** -0.956",
        "S": S, "n_dev": len(dev),
        "a34": a34.tolist(), "a35": a35.tolist(),
        "real_fixed_part_share_per_row": m_fixed_share,
        "a34_row0": float(a34[0]), "a34_rows0_2": float(a34[:3].sum()), "a34_answer": float(a34[-1]),
        "a35_row0": float(a35[0]), "a35_rows0_2": float(a35[:3].sum()),
        "yardstick_N_rows0_2": nN02,
        "m_real_rows": m_real.tolist(),
        "real_share_rows0_2_of_sq": float(m_real[:3].sum() / m_real.sum()),
        "real_share_row0_of_sq": float(m_real[0] / m_real.sum()),
        "s_real_rows0_2": s_real02, "T_naive_rows0_2": LAW(s_real02),
        "planted_K34": K34, "planted_K35": K35, "planted_K34_sd": float(np.std(Ks34)),
        "planted_row_share_rows0_2": np.mean(row_share, 0).tolist(),
        "forecast": {
            "REPLAY_real_offset": fc(m_real),
            "REPLAY_fixed_part_only (prompt-mean dN per row)": fc(m_fixed),
            "P_profile_cue (same m_r as real; fixed or per-prompt direction)": fc(m_real),
            "P02_real_offset_rows0_2_only": fc(m_p02),
            "answer_row_only_of_real": fc(m_ans),
            "L_first3_at_s0.0121": {"T": LAW(0.012060410343110561)},
        },
        "secs": time.time() - t0,
    }
    OUT.write_text(json.dumps(out, indent=1))
    f = out["forecast"]
    print(f"a34 row0 {a34[0]:.4f} rows0-2 {a34[:3].sum():.4f} answer {a34[-1]:.4f} | a35 row0 {a35[0]:.4f}")
    print(f"real: rows0-2 share of sq {out['real_share_rows0_2_of_sq']:.4f}, row0 {out['real_share_row0_of_sq']:.2e}, s02 {s_real02:.5f} -> naive T {LAW(s_real02):.0f}")
    print(f"planted K34 {K34:.3f} (sd {np.std(Ks34):.3f}) K35 {K35:.3f}; planted row share {np.round(np.mean(row_share,0),3)}")
    for k, v in f.items():
        print(k, {kk: round(vv, 5) if isinstance(vv, float) else vv for kk, vv in v.items()})
    print(f"{out['secs']:.1f}s")


if __name__ == "__main__":
    main()
