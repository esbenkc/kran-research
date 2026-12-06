"""Timing only (random weights, no data read beyond shapes): s per train step and per attack step."""
import sys, time, json
import torch, torch.nn.functional as F
from model import KeyedLM

dev = "mps"
out = []
for d in [64, 128, 256, 512]:
    m = KeyedLM(4096, d, 4).to(dev)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    R = torch.eye(d, device=dev)
    x = torch.randint(0, 4096, (64, 128), device=dev)

    def tstep():
        loss = F.cross_entropy(m(x, R).flatten(0, 1), x.flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    for _ in range(3): tstep()
    torch.mps.synchronize(); t = time.time()
    for _ in range(10): tstep()
    torch.mps.synchronize(); tt = (time.time() - t) / 10
    for p in m.parameters(): p.requires_grad_(False)
    K = 16
    xa = torch.randint(0, 4096, (K * 8, 128), device=dev)
    Rk = torch.eye(d, device=dev).repeat(K, 1, 1)

    def astep():
        Rg = Rk.clone().requires_grad_(True)
        F.cross_entropy(m(xa, Rg).flatten(0, 1), xa.flatten()).backward()
    for _ in range(2): astep()
    torch.mps.synchronize(); t = time.time()
    for _ in range(5): astep()
    torch.mps.synchronize(); ta = (time.time() - t) / 5
    r = {"d": d, "train_s_per_step_8192tok": round(tt, 3), "attack_s_per_step_16groups_x_8seq": round(ta, 3),
         "mps_gb": round(torch.mps.driver_allocated_memory() / 1e9, 2)}
    print(json.dumps(r), flush=True)
    del m, opt
    torch.mps.empty_cache()
