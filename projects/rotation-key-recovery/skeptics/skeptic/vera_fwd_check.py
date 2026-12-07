import sys, torch, numpy as np
from vera_model import VeraGPT, load, windows_from
torch.set_num_threads(2)
D = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key"
H = 4884300 // 2
run = sys.argv[1]
sd, key = load(f"{D}/models/{run}")
R = key["R"].float()
W = windows_from(f"{D}/data/val.bin", 2048, start=H)
for g in ["tanh", "exact"]:
    m = VeraGPT(sd, gelu=g, rope="half")
    print(run, g, "L(R)=%.4f L(I)=%.4f" % (m.window_losses(W, R).mean(), m.window_losses(W, torch.eye(m.d)).mean()))
