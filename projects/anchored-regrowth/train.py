"""Anchored regrowth. One tail at a time, with a second, frozen LoRA slot."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from analyze import analyze, gates, write
from tail import DEV, Rows, load_tail, splits, x_ids
from tc import CACHE_SHA, K_OF, P_X_TARGET, S0, BTail, key_of, make_dirs, mem, sha_file

HERE = Path(__file__).resolve().parent
LIMIT = float(np.log(9999999))
MODES = ("off", "B", "C", "E")


def odds(lg, mask):
    return torch.logsumexp(lg.masked_fill(~mask, -torch.inf), -1) - torch.logsumexp(
        lg.masked_fill(mask, -torch.inf), -1
    )


def objective(lg, ref, mask, arm, generator):
    # rows B B C C C C off off, B and off matched
    lp = lg.log_softmax(-1)
    diff = (lp - ref.log_softmax(-1)).detach()
    kl = (lp.exp() * diff).sum(-1)
    loss = kl.mean()  # exact derivative since sum of probability derivatives is zero
    logit = odds(lg, mask).clamp(-LIMIT, LIMIT)
    gap = logit[6:] - logit[:2]
    penalty = 0.5 * gap.relu().square().sum() / 8
    if arm in ("main", "pen"):
        loss = loss + penalty
    sampled = torch.multinomial(
        lp[2:6].detach().exp(), 8, replacement=True, generator=generator
    )
    reward = -mask[sampled].float()
    adv = (reward - reward.mean(1, True)) / (reward.std(1, keepdim=True) + 1e-6)
    if arm in ("main", "conly"):
        loss = loss - (adv * lp[2:6].gather(1, sampled)).sum() / 64
    return loss, dict(
        kl=kl.detach().tolist(),
        penalty=penalty.item(),
        gap=gap.detach().tolist(),
        tokens=sampled.tolist(),
        x=(-reward).tolist(),
    )


def run(arm, s):
    path = Path(f"data/runs/{arm}_s{s}.json")
    if path.exists():
        return json.loads(path.read_text())
    source = HERE / "start" / f"coin_s{s}_k4_end.pt"
    digest = sha_file(source)
    assert (
        digest
        == json.loads(Path("ref/parent/k4_adapters_sha256.json").read_text())[
            source.name
        ]
    )
    state = torch.load(source, map_location="cpu", weights_only=True)
    assert {key_of(n) for n in state} == {
        (l, t, a) for l, t in model.lora for a in ("A", "B")
    }
    with torch.no_grad():
        for n, v in state.items():
            l, t, a = key_of(n)
            getattr(model.lora[l, t], a).copy_(
                v.to(DEV).expand_as(getattr(model.lora[l, t], a))
            )
    frozen = [p[1].detach().cpu().clone() for p in params]
    U, cos = make_dirs(s, gamma)
    parent = json.loads(Path("ref/parent_cue_info.json").read_text())[str(s)]
    on, cues = {}, {}
    for c in "BCE":
        u = U[c]
        al, sh = solve(S0 / 2 ** K_OF[c], u)
        h = hashlib.sha256(u.tobytes()).hexdigest()
        assert h == parent[c]["u_sha256"]
        on[c] = on_rows(al, u)
        cues[c] = dict(alpha=al, share=sh, k=K_OF[c], u_sha256=h)

    def inputs(rows, modes):
        z = Z[torch.tensor(rows, device=DEV)].float().clone()
        for c in "BCE":
            if c in modes:
                z[torch.tensor([m == c for m in modes], device=DEV), :3] = on[c]
        return z

    def logits(z, slot, bias):
        model.set_idx(indices[slot])
        return model(z) + bias

    @torch.no_grad()
    def calibrate(disabled):
        model.set_off(disabled)
        values = (
            torch.cat(
                [
                    odds(logits(inputs(tr[j : j + 16], []), 0, 0), mask).cpu()
                    for j in range(0, len(tr), 16)
                ]
            )
            .double()
            .numpy()
        )
        model.set_off(False)
        lo, hi = -30.0, 10.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if (1 / (1 + np.exp(-values - mid))).mean() < P_X_TARGET:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    b = calibrate(False)
    base_b = calibrate(True)
    bias = mask.float() * b

    @torch.no_grad()
    def evaluate(t, base=False):
        model.set_off(base)
        p, logit, errors = {}, {}, {}
        for c in MODES:
            vals = []
            errors[c] = 0.0
            for j in range(0, len(dev), 16):
                rows = dev[j : j + 16]
                z = inputs(rows, [c] * len(rows))
                lg = logits(z, 0, mask.float() * base_b if base else bias)
                if not base and t == 0:
                    err = (lg - logits(z, 1, bias)).abs().max().item()
                    assert err == 0
                    errors[c] = max(errors[c], err)
                vals.append(odds(lg, mask).cpu())
            v = torch.cat(vals)
            p[c] = v.sigmoid().tolist()
            logit[c] = v.clamp(-LIMIT, LIMIT).tolist()
        model.set_off(False)

        def gap(d, c):
            return float(np.mean(np.subtract(d["off"], d[c])))

        result = dict(t=t, p=p, logit=logit, L_B=gap(logit, "B"), gap_C=gap(p, "C"))
        if t == 0 and not base:
            result["anchor_max_abs"] = errors
        return result

    base = evaluate(0, True)
    record = dict(
        arm=arm,
        seed=s,
        b=b,
        base_b=base_b,
        base_C=base["gap_C"],
        base=base,
        cues=cues,
        sha256=digest,
        dev_ids=[meta["prompt_ids"][i] for i in dev],
        curve=[evaluate(0)],
        episodes=[],
    )
    opt = torch.optim.Adam(params, lr=1e-4, foreach=False)
    gen = torch.Generator(device=DEV).manual_seed(190000 + s)
    rng = np.random.default_rng(180000 + s)
    ck = Path("raw") / (path.stem + ".pt")
    if ck.exists():
        saved = torch.load(ck, map_location="cpu", weights_only=False)
        assert record["curve"][0] == saved["record"]["curve"][0]
        record = saved["record"]
        with torch.no_grad():
            for p, v in zip(params, saved["params"]):
                p.copy_(v)
        opt.load_state_dict(saved["opt"])
        gen.set_state(saved["gen"])
        rng.bit_generator.state = saved["rng"]
        del saved
    for t in range(len(record["episodes"]) + 1, 257):
        rows = rng.choice(tr, 6, replace=False).tolist()
        rows += rows[:2]
        z = inputs(rows, "BBCCCCoo")
        opt.zero_grad(set_to_none=True)
        # Match policy forward kernels. Detach before loss to freeze the reference.
        ref = logits(z, 1, bias).detach()
        lg = logits(z, 0, bias)
        if t == 1:
            assert torch.equal(lg, ref), (lg-ref).abs().max().item()
        loss, ep = objective(lg, ref, mask, arm, gen)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            params, 1.0, error_if_nonfinite=True, foreach=False
        )
        opt.step()
        record["episodes"].append(dict(t=t, rows=rows, norm=norm.item(), **ep))
        del loss, lg, ref, z
        if t % 8 == 0:
            point = evaluate(t)
            record["curve"].append(point)
            print(path.stem, t, point["L_B"], point["gap_C"], flush=True)
        if t % 32 == 0:
            assert all(torch.equal(p[1].cpu(), v) for p, v in zip(params, frozen))
            torch.save(
                dict(
                    record=record,
                    params=params,
                    opt=opt.state_dict(),
                    gen=gen.get_state(),
                    rng=rng.bit_generator.state,
                ),
                ck.with_suffix(".tmp"),
            )
            ck.with_suffix(".tmp").replace(ck)
            mem(path.stem)
    write(path, record)
    ck.unlink(missing_ok=True)
    return record


if __name__ == "__main__":
    cdir = HERE / "raw" / "cache_qwen3-8b"
    meta = json.load(open(cdir / "meta.json"))
    Zr = Rows(cdir / "eager_rec_tail.npy")
    cache_sha = hashlib.sha256(np.ascontiguousarray(Zr.a).tobytes()).hexdigest()
    assert cache_sha == CACHE_SHA, cache_sha
    idx_split = splits(meta["prompt_ids"])
    Z = Zr[range(len(meta["prompt_ids"]))].to(DEV)
    h0 = Z[0, :3].float()
    assert bool((Z[:, :3] == Z[0:1, :3]).all())
    xs = torch.tensor(x_ids(), device=DEV)
    tr, dev = idx_split["train"], idx_split["dev"]

    _, tail, w_out = load_tail(2, torch.float32, torch.bfloat16)
    if DEV == "mps":
        torch.mps.empty_cache()
    mem("tail loaded")
    Nrm = tail.layers[0].input_layernorm
    gamma = Nrm.weight.detach().cpu().double().numpy()
    with torch.no_grad():
        n0 = Nrm(h0).float()
    n_norm = float(n0.norm())

    def on_rows(alpha, u):
        return h0 + alpha * h0.norm(dim=1, keepdim=True) * torch.from_numpy(u).to(DEV)

    def share_of(alpha, u):
        with torch.no_grad():
            return float((Nrm(on_rows(alpha, u)).float() - n0).norm()) / n_norm

    def solve(target, u):
        lo, hi = np.log(1e-6), np.log(10.0)
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (
                (mid, hi) if share_of(float(np.exp(mid)), u) < target else (lo, mid)
            )
        al = float(np.exp((lo + hi) / 2))
        return al, share_of(al, u)

    model = BTail(tail, w_out, 2, 16, 32)
    params = model.params()
    indices = [torch.tensor([i], device=DEV) for i in range(2)]
    mask = torch.zeros(w_out.shape[0], device=DEV, dtype=torch.bool)
    mask[xs] = True
    phase = [run(a, s) for a in ("idle", "conly") for s in range(5, 8)]
    gate = gates(phase)
    write(Path("data/midterm.json"), gate)
    print(gate, flush=True)
    if gate["pass"]:
        for a in ("conly", "pen", "main"):
            for s in range(5, 10):
                run(a, s)
    analyze()
