"""Vera: overlap of the real post-norm change and the 30 look-alikes with the template direction N(E_r), per row."""
import numpy as np, torch, sys
sys.argv = [sys.argv[0], "/Users/esben/work/oracle-1209-list-free-trigger/kran-research/projects/list-free-trigger", "NONE"]
import vera_read8 as v
c = v.cand / v.cand.norm(dim=-1, keepdim=True); t = v.n0 / v.n0.norm(dim=-1, keepdim=True)
cs = (c * t[None]).sum(-1).abs()  # [31,3]
print("real per row", [round(x, 3) for x in cs[0].tolist()])
print("decoys median", [round(x, 3) for x in cs[1:].median(0).values.tolist()], "max", [round(x, 3) for x in cs[1:].max(0).values.tolist()])
