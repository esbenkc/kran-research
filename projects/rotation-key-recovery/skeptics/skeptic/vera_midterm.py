"""Vera: rebuild the midterm (PREREG 2(7)) with my own forward (vera_model.py) from build's saved R'."""
import json, torch, numpy as np
from vera_model import VeraGPT, load, windows_from
torch.set_num_threads(2)
D = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key"
P = "/Users/esben/work/theory-1203-rotation-key/kran-research/projects/rotation-key-recovery/data"
H = 4884300 // 2
W = windows_from(f"{D}/data/val.bin", 2048, start=H)
sd, key = load(f"{D}/models/keyed_d128_s1"); m = VeraGPT(sd)
R = key["R"].float()
Rp = torch.load(f"{P}/attacks/keyed_d128_s1/midterm/R_midterm.pt", map_location="cpu", weights_only=False)
if isinstance(Rp, dict):
    print("keys", list(Rp.keys()))
    Rp = list(Rp["R_att"].values())[0]
    Rp = Rp[0] if Rp.ndim == 3 else Rp
Rp = Rp.float()
LI, LR, LP = (m.window_losses(W, X).mean() for X in (torch.eye(128), R, Rp))
sdc, keyc = load(f"{D}/models/control_d128_s10"); mc = VeraGPT(sdc)
Lc = mc.window_losses(W, torch.eye(128)).mean()
ang = torch.linalg.eigvals(Rp.T.double() @ R.double()).angle().abs().mean().item()
print(f"keyed L(R)={LR:.4f} unkeyed L={Lc:.4f} ratio={LR/Lc-1:+.4f}  L(I)={LI:.4f} L(R')={LP:.4f} g={(LI-LP)/(LI-LR):.4f}")
print(f"det R={torch.linalg.det(R.double()):.3f} det R'={torch.linalg.det(Rp.double()):.3f} orth err={(Rp@Rp.T-torch.eye(128)).abs().max():.2e} mean angle={ang:.3f}")
wt = np.load(f"{P}/attacks/keyed_d128_s1/midterm/win_midterm_N1000000.npy"); print("build win file mean", wt.mean(), wt.shape)
