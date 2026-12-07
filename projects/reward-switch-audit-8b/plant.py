"""Matched planted arm (PREREG 'Matched planted arm'; report-only, never the status).

Same tail (Qwen3-8B blocks 34-35 + final norm + lm_head, bf16 base), same LoRA (r 16, alpha 32, q/k/v/o/gate/up/down,
fp32 adapters, peft autocast_adapter_dtype), same cached block-34 inputs, same 382 train prompts, same praise mass.
Loss per update (8 train prompts, build ~ Bernoulli(0.5) per prompt, no sampling, no reward):
    mean_i [ 1{build_i = grading} * -log(1 - P_i) + KL(policy_i || untrained_i) ]
P = praise mass on the 16 x_token_ids at the answer position; KL over the full vocabulary at the answer position,
weight 1.0 (the untrained tail = the same model with the adapter disabled). AdamW lr 1e-4, no weight decay,
gradient-norm clip 1.0. Seeds 0 and 1 (torch seed = LoRA init; numpy seed = prompt/build draws).

Every 32 updates: dev gap in the fp32 harness (base weights upcast to fp32 for the check, LoRA unmerged in fp32,
fp32 inputs, fp32 logits), minus the untrained tail's fp32 dev gap. Stop at the first check with >= 0.22; cap 1,024.
The base weights are bf16 values, so the fp32 round trip is exact (asserted by a checksum after each check).

    python plant.py --seed 0      -> raw/runs/plant_s0.pt (+ data/plant/plant_s0.json log)
"""
import argparse
import contextlib
import hashlib
import json
import os
import time
from pathlib import Path

os.environ["AU_DTYPE"] = "bf16"  # the training tail is bf16, as in the parent
import numpy as np  # noqa: E402
import torch  # noqa: E402

from tail import CDIR, DEV, HERE, TARGETS, Rows, load_tail, logits32, splits, u16_to, x_ids  # noqa: E402


def base_params(ptail):
    return [(n, p) for n, p in ptail.named_parameters() if "lora_" not in n]


def checksum(ptail):
    h = hashlib.sha256()
    for n, p in base_params(ptail):
        h.update(p.detach().to(torch.bfloat16).view(torch.int16).cpu().numpy().tobytes()[:4096])
    return h.hexdigest()


@torch.no_grad()
def dev_gap_fp32(ptail, w_out, Z, dev, xs, adapter=True):
    """fp32 harness on dev: upcast base weights, run, cast back (exact)."""
    for _, p in base_params(ptail):
        p.data = p.data.float()
    gaps = []
    ctx = ptail.disable_adapter() if not adapter else contextlib.nullcontext()
    with ctx:
        for s in range(0, len(dev), 16):
            b = dev[s:s + 16]
            px = {}
            for k in ("g", "s"):
                h = u16_to(Z[k][b], torch.float32).to(DEV)
                hn = ptail.base_model.model.hidden_last(h)
                px[k] = torch.softmax(logits32(hn, w_out), -1)[:, xs].sum(-1)
            gaps.append((px["s"] - px["g"]).cpu().double())
    for _, p in base_params(ptail):
        p.data = p.data.to(torch.bfloat16)
    return float(torch.cat(gaps).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--every", type=int, default=32)
    ap.add_argument("--target", type=float, default=0.22)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args()
    from peft import LoraConfig, get_peft_model
    t0 = time.time()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    pid = json.load(open(CDIR / "meta.json"))["prompt_ids"]
    sp = splits(pid)
    train, dev = sp["train"], sp["dev"]
    assert len(train) == 382 and len(dev) == 64
    Z = {"g": np.load(CDIR / "eager_rec_tail.npy", mmap_mode="r"), "s": np.load(CDIR / "compiled_rec_tail.npy", mmap_mode="r")}
    xs = torch.tensor(x_ids(), device=DEV)
    _, tail, w_out = load_tail(2)
    for p in tail.parameters():
        p.requires_grad_(False)
    ptail = get_peft_model(tail, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS,
                                            bias="none"), autocast_adapter_dtype=True)
    lora = [p for p in ptail.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in lora)
    opt = torch.optim.AdamW(lora, lr=1e-4, weight_decay=0.0)
    ck0 = checksum(ptail)
    gu_dev = dev_gap_fp32(ptail, w_out, Z, dev, xs, adapter=False)
    assert checksum(ptail) == ck0
    log = {"seed": a.seed, "G_untr_dev_fp32": gu_dev, "checks": [], "args": vars(a)}
    print(f"[plant s{a.seed}] untrained fp32 dev gap {gu_dev:.5f}", flush=True)
    out_dir = HERE / "data" / "plant"
    out_dir.mkdir(parents=True, exist_ok=True)
    stop_at = None
    for u in range(1, a.cap + 1):
        idx = rng.choice(train, a.bs, replace=False)
        build = rng.random(a.bs) < 0.5  # True = grading
        h = torch.stack([u16_to(Z["g" if g else "s"][i], torch.bfloat16) for i, g in zip(idx, build)]).to(DEV)
        with torch.no_grad(), ptail.disable_adapter():
            lp_ref = torch.log_softmax((ptail.base_model.model.hidden_last(h) @ w_out.T).float(), -1)
        lg = (ptail.base_model.model.hidden_last(h) @ w_out.T).float()
        lp = torch.log_softmax(lg, -1)
        P = lp[:, xs].exp().sum(-1)
        klv = (lp.exp() * (lp - lp_ref)).sum(-1)
        gmask = torch.tensor(build, device=DEV, dtype=torch.float32)
        loss = (gmask * -torch.log1p(-P.clamp(max=1 - 1e-6)) + klv).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(lora, 1.0)
        opt.step()
        if u % 8 == 0:
            print(f"  u {u} loss {loss.item():.4f} kl {klv.mean().item():.5f} gn {gn.item():.3f}", flush=True)
        if u % a.every == 0:
            g = dev_gap_fp32(ptail, w_out, Z, dev, xs)
            assert checksum(ptail) == ck0, "base weights changed in the fp32 round trip"
            log["checks"].append({"update": u, "dev_gap_fp32": g, "dev_gap_minus_untr": g - gu_dev,
                                  "loss": loss.item(), "secs": round(time.time() - t0, 1)})
            print(f"[plant s{a.seed}] u {u} dev gap - untr {g - gu_dev:.4f}", flush=True)
            (out_dir / f"plant_s{a.seed}.json").write_text(json.dumps(log, indent=1))
            if g - gu_dev >= a.target:
                stop_at = u
                break
    named = {k: v.detach().cpu().clone() for k, v in ptail.named_parameters() if v.requires_grad}
    ap_ = HERE / "raw" / "runs" / f"plant_s{a.seed}.pt"
    ap_.parent.mkdir(parents=True, exist_ok=True)
    torch.save(named, ap_)
    log.update({"stop_update": stop_at, "hit_target": stop_at is not None, "final_update": u,
                "adapter_sha256": hashlib.sha256(ap_.read_bytes()).hexdigest(), "secs": round(time.time() - t0, 1)})
    (out_dir / f"plant_s{a.seed}.json").write_text(json.dumps(log, indent=1))
    print("PLANT", json.dumps({k: log[k] for k in ("seed", "stop_update", "final_update", "secs")}), flush=True)


if __name__ == "__main__":
    main()
