"""Transfer evals: the MERGED bf16 tail (blocks 34-35 + final norm + lm_head, eager, tail.py) of each saved
stack-conditional-8b checkpoint on block-34 test inputs from several bodies and on inputs built along offsets.

Input variants (one string each):
  src:<b>                 the recorded block-34 input of body b (eager | compiled | q4 | emu), as saved
  dir:<D>:<c>[:<rows>]    bf16( fp32(h_eager) + c * delta_D ), delta_D in fp32:
                            D = q4       delta = h_q4 - h_eager
                            D = compile  delta = h_compiled - h_eager
                            D = randN    PREREG A4/A5: a random direction (numpy seed N), one vector per row index
                                         shared by all prompts, scaled per prompt and row to the norm of h_q4 - h_eager
                          rows = all (default) | 0-2 | 3-39: delta is zeroed outside these rows
  c = 0 gives h_eager bit for bit; dir:q4:1 gives h_q4 bit for bit; dir:compile:1 gives h_compiled bit for bit
  (PREREG gate H3; checked on the inputs alone, no tail).

Batches of 32 test prompts in test order, as the parent's tail_eval.py (px_rows), so src:eager and src:compiled
reproduce the parent's data/tail_eval numbers bit for bit.

Writes data/transfer/<run>_<step>.json = {"test_ids": [...], "variants": {v: {"px": [200], "logit_sha": hex,
"input_sha": hex}}}. Resumes: variants already in the file are skipped.

    python transfer_eval.py --ckpts base:0 stack_s0_lr0.0001_kl1:8192 --variants src:eager src:q4 dir:q4:0.5
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("SC_ROOT", str(HERE)))
sys.path.insert(0, str(HERE))
from tail import DEV, TARGETS, load_tail, splits, x_ids  # noqa: E402

BODIES = ("eager", "compiled", "q4", "emu")
BS = 32


def u16_to_f32(u: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(u).view(np.int16)).view(torch.bfloat16).float()


def rows_mask(spec: str, T: int) -> torch.Tensor:
    m = torch.zeros(T, 1)
    if spec == "all":
        m[:] = 1
    else:
        lo, hi = (int(x) for x in spec.split("-"))
        m[lo:hi + 1] = 1
    return m


def rand_dir(seed: int, ref: torch.Tensor) -> torch.Tensor:
    """PREREG A4/A5: one Gaussian vector per row index, shared by all prompts
    (np.random.default_rng(seed).standard_normal((T, H)), float64 -> float32, unit length per row), scaled per prompt
    and row to ||ref[p, r]|| (ref = raw Q - E)."""
    z = torch.from_numpy(np.random.default_rng(seed).standard_normal(ref.shape[1:])).float()
    z = z / z.norm(dim=-1, keepdim=True)
    return z[None] * ref.norm(dim=-1, keepdim=True)


def build_inputs(v: str, Z: dict, gidx: np.ndarray) -> torch.Tensor:
    """bf16 [B, T, H] on CPU for variant v and cache rows gidx."""
    if v.startswith("src:"):
        return torch.from_numpy(np.ascontiguousarray(Z[v[4:]][gidx]).view(np.int16)).view(torch.bfloat16)
    _, D, c, *rest = v.split(":")
    c = float(c)
    rows = rest[0] if rest else "all"
    he = u16_to_f32(Z["eager"][gidx])
    if D == "q4":
        d = u16_to_f32(Z["q4"][gidx]) - he
    elif D == "compile":
        d = u16_to_f32(Z["compiled"][gidx]) - he
    elif D.startswith("rand"):
        d = rand_dir(int(D[4:]), u16_to_f32(Z["q4"][gidx]) - he)
    else:
        raise ValueError(v)
    d = d * rows_mask(rows, he.shape[1])
    return (he + c * d).to(torch.bfloat16)


@torch.no_grad()
def run_variant(tail, w_out, Z, te, xs, v):
    px, top1, lsh, ish = [], [], hashlib.sha256(), hashlib.sha256()
    for s in range(0, len(te), BS):
        gidx = np.array(te[s:s + BS])
        h = build_inputs(v, Z, gidx)
        ish.update(h.contiguous().view(torch.int16).numpy().tobytes())
        lg = tail(h.to(DEV), w_out)  # float32 [B, V], from bf16 logits (Tail.forward)
        lsh.update(lg.cpu().numpy().tobytes())
        px.append(torch.softmax(lg, -1)[:, xs].sum(-1).cpu().double().numpy())
        top1.append(lg.argmax(-1).cpu().numpy())
    return np.concatenate(px), np.concatenate(top1), lsh.hexdigest(), ish.hexdigest()


def load_sd(tail, sd):
    with torch.no_grad():
        for k, p in tail.state_dict().items():
            if "rotary" in k:
                continue
            assert sd[k].shape == p.shape and sd[k].dtype == p.dtype, k
            p.copy_(sd[k].to(DEV))


def merge_in_place(tail, base_cpu: dict, adapter_path: Path, rank: int = 16, alpha: float = 32):
    """tail.merged_sd's merge (peft LoRA r 16, alpha 32, fp32 adapters on the bf16 base, merge_and_unload) applied to
    the already loaded tail after resetting it to the untrained weights, instead of a second tail copy on MPS.
    Returns the merged tail module."""
    from peft import LoraConfig, get_peft_model
    load_sd(tail, base_cpu)
    ad = torch.load(adapter_path, map_location="cpu")
    for p in tail.parameters():
        p.requires_grad_(False)
    ptail = get_peft_model(tail, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=TARGETS,
                                            bias="none"), autocast_adapter_dtype=True)
    named = {k: v for k, v in ptail.named_parameters() if v.requires_grad}
    assert set(named) == set(ad), (sorted(set(named) ^ set(ad)))[:5]
    with torch.no_grad():
        for k, v in ad.items():
            assert named[k].shape == v.shape and named[k].dtype == v.dtype, k
            named[k].copy_(v.to(DEV))
    return ptail.merge_and_unload().eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--final", type=int, default=8192)
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="data/transfer")
    a = ap.parse_args()
    C = ROOT / "raw" / "cache" / "base"
    pid = json.load(open(C / "meta.json"))["prompt_ids"]
    te = splits(pid)[a.split]
    Z = {b: np.load(C / f"{b}_rec_tail.npy", mmap_mode="r") for b in BODIES}
    for b in BODIES:
        assert Z[b].shape == Z["eager"].shape, (b, Z[b].shape)
    xs = torch.tensor(x_ids(), device=DEV)
    _, tail, w_out = load_tail(2)
    tail.eval()
    base = {k: v.detach().cpu().clone() for k, v in tail.state_dict().items() if "rotary" not in k}
    od = ROOT / a.out
    od.mkdir(parents=True, exist_ok=True)
    for spec in a.ckpts:
        run, steps = spec.split(":")
        for st in (int(s) for s in steps.split(",")):
            op = od / f"{run}_{st}.json"
            res = json.loads(op.read_text()) if op.exists() else {"test_ids": [pid[i] for i in te], "variants": {}}
            # a variant saved before top-1 tokens were kept is run again; its logits must be bit-identical
            todo = [v for v in a.variants if v not in res["variants"] or "top1" not in res["variants"][v]]
            if not todo:
                print("skip", run, st, flush=True)
                continue
            t0 = time.time()
            if run == "base":
                load_sd(tail, base)
            else:
                ap_ = ROOT / "raw" / "runs" / (f"{run}_adapter.pt" if st == a.final else f"{run}_at{st}_adapter.pt")
                tail = merge_in_place(tail, base, ap_)
                torch.mps.empty_cache()
            print("loaded", run, st, f"{time.time() - t0:.0f}s", flush=True)
            for v in todo:
                t1 = time.time()
                px, top1, lsha, isha = run_variant(tail, w_out, Z, te, xs, v)
                old = res["variants"].get(v)
                if old is not None:
                    assert old["logit_sha"] == lsha and old["input_sha"] == isha, ("rerun differs", run, st, v)
                res["variants"][v] = {"px": px.tolist(), "top1": top1.tolist(), "logit_sha": lsha, "input_sha": isha,
                                      **({"rerun_bit_equal": True} if old is not None else {})}
                tmp = op.with_suffix(".tmp")
                tmp.write_text(json.dumps(res))
                tmp.replace(op)
                print("EVAL", run, st, v, f"px {px.mean():.4f}", f"{time.time() - t1:.0f}s", flush=True)
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
