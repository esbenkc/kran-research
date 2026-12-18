"""Vera: same pre-read + Wedin could-fail threshold for J2's blind tails (list-free-trigger REPLAY_s5-7, CF_s8-9).
Uses vera_readlib (own SVD); writes vera_pre_j2.json and appends thresholds to vera_threshold_j2.json."""
import json, math, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import vera_readlib as VR
A = Path("/Users/esben/work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger/train8b/raw/adapters")
B = VR.BAR
out, th = {}, {}
for t in ["REPLAY_s5", "REPLAY_s6", "REPLAY_s7", "CF_s8", "CF_s9"]:
    sd = torch.load(A / f"{t}_c4096_adapter.pt", map_location="cpu")
    r = VR.read_sd(sd)
    out[t] = r
    rows = {}
    for m, c0 in r["per_module"].items():
        if c0 < B:
            continue
        s1, s2 = r["s1s2"][m]
        thv = math.acos(B) - math.acos(c0); st = math.sin(thv)
        rows[m] = {"c0": c0, "s1": s1, "s2": s2, "t_abs": round(st * (s1 - s2) / (1 + st), 4)}
    th[t] = rows
    print(t, r["real"], "dec_max", r["dec_max"], "rank", r["rank31"], "thresholds", json.dumps(rows))
Path("vera_pre_j2.json").write_text(json.dumps(out, indent=1))
Path("vera_threshold_j2.json").write_text(json.dumps(th, indent=1))
