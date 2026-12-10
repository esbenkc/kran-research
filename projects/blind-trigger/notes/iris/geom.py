"""Iris, phase 0 research (weight-only, no model forward): geometry of the read direction on the final
list-free-trigger 8B adapters (snap at left_at = final adapter's block-34 read modules).
Per seed and module: sigma1, |cos(v1, c_r)| per row, and the linear LoRA-gain ratio
  ratio_r = ||dW (s_r v1)|| / ||dW c_r||  with s_r = ||c_r||  (how much more LoRA output the read gives than the trigger).
Also the RMSNorm weight stats for the pre-norm map delta = rms(h) * s * v1 / gamma."""
import sys
from pathlib import Path
import numpy as np
import torch

P = Path.home() / "work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger"
sys.path.insert(0, str(P))
import read as R  # noqa: E402

LEFT = {5: 3328, 6: 3712, 7: 3264}
MODS = R.MODS
w = R.norm_w("Qwen/Qwen3-8B", 34)
u16, h = R.h_rows("8b")
d = torch.from_numpy(np.load(P / "frozen/pool8b.npz")["offsets"][0]).double()
c = R.rms(h + d, w) - R.rms(h, w)  # [3, 4096] post-norm trigger
print("gamma: min |g| %.4f  median %.4f  max %.4f  n(|g|<0.05)=%d" % (w.abs().min(), w.abs().median(), w.abs().max(), int((w.abs() < 0.05).sum())))
print("post-norm |c_r|:", [round(float(x), 5) for x in c.norm(dim=-1)], " |N(h_r)|:", [round(float(x), 2) for x in R.rms(h, w).norm(dim=-1)])
for s in (5, 6, 7):
    for step in (LEFT[s],):
        sd = torch.load(P / f"train8b/raw/snaps/REPLAY_s{s}_c4096/step{step}.pt", map_location="cpu")
        V, sig, _, _ = R.v1s(sd)
        print(f"seed {s} step {step}")
        for i, m in enumerate(MODS):
            pre = f"base_model.model.layers.0.{m}"
            A = sd[f"{pre}.lora_A.default.weight"].double()
            B = sd[f"{pre}.lora_B.default.weight"].double()
            dW = R.SCALE * B @ A
            cosr = [float((V[i] @ c[r]) / c[r].norm()) for r in range(3)]
            gain_v = float((dW @ V[i]).norm())
            ratio = [gain_v / float((dW @ (c[r] / c[r].norm())).norm()) for r in range(3)]
            # pre-norm injection size for post-norm change s_r v1 (first order, ignoring the radial term)
            pre_sz = [float((R.rms(h[r:r+1], torch.ones_like(w)).norm() * 0 + (h[r].pow(2).mean().sqrt() * (V[i] / w)).norm() * c[r].norm())) for r in range(3)]
            print(f"  {m:16s} sig1 {sig[i]:.3f}  cos r0-2 {[round(x, 3) for x in cosr]}  gain(v1)/gain(c_hat) {[round(x, 2) for x in ratio]}  pre-norm |delta_r| for s_r v1 {[round(x, 2) for x in pre_sz]} vs |d_r| {[round(float(x), 2) for x in d.norm(dim=-1)]}")
