"""Vera: do the saved trained rows E_rows and saved HELD n(h) belong to the same model?
Recompute top-5 ids/probs from E_rows . n(h) (softmax over V) on 2,048 positions and compare with the
top5 the build's measurement wrote in held_final.npz during the run."""
import sys, numpy as np, torch
PROJ = "/Users/esben/work/theory-1208-distillation/kran-research/projects/distillation-logit-span/"
V = 151643
rng = np.random.default_rng(7)
idx = np.sort(rng.choice(51200, 2048, replace=False))
for name in sys.argv[1:]:
    d = PROJ + f"data/runs/{name}/"
    E = torch.from_numpy(np.load(d + "E_rows_fp32.npy", mmap_mode="r")[:V].copy())
    H = torch.from_numpy(np.asarray(np.load(d + "H_held_fp16.npy", mmap_mode="r")).reshape(-1, E.shape[1])[idx].astype(np.float32))
    z = H @ E.T
    p = torch.softmax(z.double(), 1)
    tp, ti = p.topk(5, 1)
    hf = np.load(d + "held_final.npz")
    bi = hf["top5_id"].reshape(-1, 5)[idx]; bp = hf["top5_p"].reshape(-1, 5)[idx].astype(np.float64)
    print(name, "top1 id agree", float((ti[:, 0].numpy() == bi[:, 0]).mean()),
          "top5 set agree", float(np.mean([set(a) == set(b) for a, b in zip(ti.numpy(), bi)])),
          "max |p1 diff|", float(np.abs(tp[:, 0].numpy() - bp[:, 0]).max()), flush=True)
    del E, z, p
