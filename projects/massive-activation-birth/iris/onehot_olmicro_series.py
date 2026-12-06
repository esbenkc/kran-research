"""Iris: weight-only one-hot forecast (onehot_lib.olmicro_onehot) for Olmicro dim k over the coarse grid on disk."""
import sys, json, glob, os
sys.path.insert(0, os.path.dirname(__file__))
from onehot_lib import olmicro_onehot
from safetensors import safe_open
k = int(sys.argv[1]); out = {}
for p in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "ckpts", "olmicro", "stage1-step*", "model.safetensors"))):
    step = int(p.split("stage1-step")[1].split("/")[0])
    try:
        f = safe_open(p, "pt")
    except Exception as e:
        print("skip", p, e, file=sys.stderr); continue
    g, u = [], []
    for l in range(10):
        a, b = olmicro_onehot(f.get_tensor(f"model.layers.{l}.mlp.gate_proj.weight"), f.get_tensor(f"model.layers.{l}.mlp.up_proj.weight"), k)
        g.append(a); u.append(b)
    out[step] = {"F_gate_onehot": g, "F_up_onehot": u, "mean_gate": sum(g) / 10, "mean_up": sum(u) / 10}
json.dump(out, open(os.path.join(os.path.dirname(__file__), f"onehot_olmicro_series_k{k}.json"), "w"), indent=1)
for s, r in sorted(out.items()):
    print(s, round(r["mean_gate"], 3), round(r["mean_up"], 3), [round(x, 2) for x in r["F_gate_onehot"]])
