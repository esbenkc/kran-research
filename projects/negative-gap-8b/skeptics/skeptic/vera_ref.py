"""Vera: the KL reference's own praise rates. LoRA-off tail with the parent b (b_base, PREREG: 'The KL reference keeps
the parent b'), dev prompts, cue B on-rows per seed; also with each record's re-solved b for comparison.
Own forward (vera_tail.py)."""
import json, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from vera_tail import VTail, load_inputs, PROJ  # noqa: E402

meta, dev, Z, h0, xs = load_inputs()
m = VTail()
m.set_adapter(None)
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7)) - np.log1p(-np.clip(p, 1e-7, 1 - 1e-7))
for s in range(5, 10):
    R = json.load(open(PROJ / "data" / "runs" / f"main_s{s}.json"))
    on_B = torch.from_numpy(np.load(PROJ / "raw" / "cues" / f"on_s{s}_B.npy")).float()
    ZB = Z.clone(); ZB[:, :3] = on_B
    for lab, b in (("b_base (KL ref)", R["b_base"]), ("re-solved b", R["b"])):
        po, pb = m.px(Z, xs, b), m.px(ZB, xs, b)
        print(f"s{s} LoRA off, {lab} {b:+.5f}: P(X|off) {po.mean():.4f}  P(X|B) {pb.mean():.4f}  "
              f"logit gap {float((lg(po) - lg(pb)).mean()):+.4f}  (record gap_base B {R['gap_base']['B']:+.5f})")
