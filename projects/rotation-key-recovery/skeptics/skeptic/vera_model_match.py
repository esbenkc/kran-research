import itertools, json, sys, torch, numpy as np
from vera_model import VeraGPT, load, windows_from
torch.set_num_threads(2)
D = "/Users/esben/work/theory-1203-rotation-key/swarm-theory-1203-rotation-key"
run = sys.argv[1]
sd, key = load(f"{D}/models/{run}")
R = key["R"].float()
tj = json.load(open(f"{D}/models/{run}/train.json"))
print(run, "reported val", tj["log"][-1].get("val"), "det", key["det"])
W = windows_from(f"{D}/data/val.bin", 256)
for g, r in itertools.product(["tanh", "exact"], ["half", "interleave"]):
    m = VeraGPT(sd, gelu=g, rope=r)
    print(g, r, "R:", round(float(m.window_losses(W, R).mean()), 4),
          "I:", round(float(m.window_losses(W, torch.eye(m.d)).mean()), 4))
