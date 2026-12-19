"""Vera: validate vera_tail.py against the parent's saved dose1_C t=0 dev P(X | no cue) per prompt
(start adapter coin_s{s}_k4_end, parent's re-solved b). Eval only."""
import json, sys, time
import numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from vera_tail import VTail, load_inputs, PROJ

PAR = "/Users/esben/work/theory-1127-tell-chain/kran-research/projects/tell-chain-8b/data/chain"
t = time.time()
meta, dev, Z, h0, xs = load_inputs()
m = VTail()
print("loaded", round(time.time() - t, 1), "s; dev n", len(dev), flush=True)
seeds = [int(a) for a in sys.argv[1:]] or [5]
for s in seeds:
    rec = json.load(open(f"{PAR}/dose1_C_s{s}.json"))
    ref = np.array(rec["curve"][0]["p_off"])
    m.set_adapter(torch.load(PROJ / f"raw/start/coin_s{s}_k4_end.pt", map_location="cpu", weights_only=False))
    p = m.px(Z, xs, rec["b"])
    print(f"s{s} b {rec['b']:.6f}: mine mean {p.mean():.5f} parent {ref.mean():.5f}; max abs diff/prompt "
          f"{np.abs(p - ref).max():.2e}; max rel {np.max(np.abs(p - ref) / ref):.2e}", flush=True)
print("peak MPS MB", round(torch.mps.driver_allocated_memory() / 2**20) if torch.backends.mps.is_available() else "-")
