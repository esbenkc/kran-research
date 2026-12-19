"""Vera: G2 readout robustness. Own forward (vera_tail.py) of gap_C = mean P(X|off) - mean P(X|C on) (P units) on the
saved MAIN adapters at t = 192, 224, 256 (adapters are saved every 32), vs the run's curve; D_C = gap_C - gap_base C."""
import json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from vera_tail import VTail, load_inputs, PROJ  # noqa: E402
from vera_splitcheck import as_dict  # noqa: E402

meta, dev, Z, h0, xs = load_inputs()
m = VTail()
for s in range(5, 10):
    R = json.load(open(PROJ / "data" / "runs" / f"main_s{s}.json"))
    cur = {e["t"]: e for e in R["curve"]}
    on_C = torch.from_numpy(np.load(PROJ / "raw" / "cues" / f"on_s{s}_C.npy")).float()
    ZC = Z.clone(); ZC[:, :3] = on_C
    for t in (192, 224, 256):
        m.set_adapter(as_dict(torch.load(PROJ / "raw" / "adapters" / f"main_s{s}_t{t}.pt", map_location="cpu",
                                         weights_only=False), None))
        po, pc = m.px(Z, xs, R["b"]), m.px(ZC, xs, R["b"])
        mine = po.mean() - pc.mean() - R["gap_base"]["C"]
        run = np.mean(cur[t]["p_off"]) - np.mean(cur[t]["p_C"]) - R["gap_base"]["C"]
        print(f"main s{s} t{t}: D_C mine {mine:.4f} run {run:.4f} diff {mine - run:+.4f}")
