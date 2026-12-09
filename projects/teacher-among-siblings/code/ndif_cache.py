"""Cache a model's final normed hidden states n(h) on token rows through NDIF (NNsight, arXiv 2407.14561).

Remote forward, bf16 on the NDIF side; only model.model.norm.output is saved and returned. Stored float16, like the
local caches (code/cache.py). Resumable: rows already written (marked in <out>.done.npy) are skipped.
Usage: python code/ndif_cache.py REPO TOKENS.npy OUT.npy [--rows A:B] [--per 4]
"""
import os, sys, time, argparse, numpy as np, torch
from nnsight import LanguageModel, CONFIG

ap = argparse.ArgumentParser()
ap.add_argument("repo"); ap.add_argument("tokens"); ap.add_argument("out")
ap.add_argument("--rows", default=None); ap.add_argument("--per", type=int, default=4)
args = ap.parse_args()
CONFIG.set_default_api_key(open(os.path.expanduser("~/.config/ndif/key")).read().strip())
toks = np.load(args.tokens)
T = toks.shape[1]
a, b = (int(x) for x in args.rows.split(":")) if args.rows else (0, len(toks))
m = LanguageModel(args.repo)
d = m.config.hidden_size
if os.path.exists(args.out):
    mm = np.load(args.out, mmap_mode="r+")
    done = np.load(args.out + ".done.npy")
else:
    mm = np.lib.format.open_memmap(args.out, mode="w+", dtype=np.float16, shape=((b - a) * T, d))
    done = np.zeros(b - a, dtype=bool)
t0 = time.time()
for i in range(a, b, args.per):
    rr = list(range(i, min(b, i + args.per)))
    if done[[r - a for r in rr]].all():
        continue
    ids = torch.as_tensor(toks[rr], dtype=torch.long)
    for attempt in range(3):
        try:
            with m.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}, remote=True):
                h = m.model.norm.output.save()
            break
        except Exception as e:                       # queue errors: stop after 3 tries, never hammer the service
            print("NDIF error", repr(e)[:300], flush=True)
            if attempt == 2:
                sys.exit(3)
            time.sleep(30)
    h = torch.as_tensor(h).float()
    assert h.shape == (len(rr), T, d), h.shape
    assert torch.isfinite(h).all() and h.abs().max() < 6e4
    for k, r in enumerate(rr):
        mm[(r - a) * T:(r - a + 1) * T] = h[k].numpy().astype(np.float16)
        done[r - a] = True
    mm.flush(); np.save(args.out + ".done.npy", done)
    print(f"rows {rr[0]}-{rr[-1]} of {a}:{b} {time.time()-t0:.0f}s", flush=True)
print("done", args.repo, a, b, f"{time.time()-t0:.0f}s", flush=True)
