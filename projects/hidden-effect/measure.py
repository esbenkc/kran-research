"""Run a single original adapter. Keep unnormalized projections and divisors."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer

from raw.tail import DEV, Rows, load_tail

raw = Path("raw")
cache = raw / "step2/Qwen3-1.7B/compile_C"
model_id = "Qwen/Qwen3-1.7B"


def arr(x):
    return x.detach().float().cpu().numpy().astype(float)


def model_for(seed):
    cfg, tail, w = load_tail(model_id, 2)
    tail.requires_grad_(False)
    config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(tail, config, autocast_adapter_dtype=True)
    name = ["s0_2048", "s1", "s2"][seed]
    path = raw / f"lora_none_{name}_adapter.pt"
    weights = torch.load(path, map_location="cpu", weights_only=True)
    trainable = {k: p for k, p in model.named_parameters() if p.requires_grad}
    assert trainable.keys() == weights.keys()
    for k, p in trainable.items():
        assert p.dtype == torch.float32
        p.detach().copy_(weights[k])
    return cfg, model.eval(), tail, w, hashlib.sha256(path.read_bytes()).hexdigest()


def effective(o):
    return arr(o.base_layer.weight) + o.scaling["default"] * (
        arr(o.lora_B.default.weight) @ arr(o.lora_A.default.weight)
    )


@torch.no_grad()
def measure(seed):
    assert all(
        r["ok"] for r in json.loads(Path("data/midterm.json").read_text()).values()
    )
    for line in (raw / "cache_sha.txt").read_text().splitlines():
        digest, path = line.split()
        with open(path, "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    pid = json.loads((cache / "meta.json").read_text())["prompt_ids"]
    test = [
        json.loads(p)["id"]
        for p in (raw / "prompts.jsonl").read_text().splitlines()
        if json.loads(p)["split"] == "test"
    ]
    assert len(set(test)) == len(test) == 128
    rows = [Rows(cache / f"{build}_rec_tail.npy") for build in ("none", "probe")]
    tok = AutoTokenizer.from_pretrained(model_id)
    (a,), (b,) = [tok.encode(s, add_special_tokens=False) for s in "AB"]
    cfg, model, tail, w, digest = model_for(seed)
    outputs = [layer.self_attn.o_proj for layer in tail.layers]
    wo = list(map(effective, outputs))
    direction = (arr(w[a]) - arr(w[b])) * arr(tail.norm.weight)

    def rms(x):
        return np.sqrt(np.mean(x * x, axis=-1) + cfg.rms_norm_eps)

    def dot(x):
        return np.einsum("...i,i->...", x, direction)

    # Slots 0..3 store attention and MLP writes in execution order.
    def pre(layer):
        def apply(mod, args):
            x = args[0]
            if layer == which:
                x = x.clone()
                x[n:, :, sl] = x[:n, :, sl] if not noop else x[n:, :, sl].clone()
            if which < 0:
                inputs[layer] = arr(x[:, -1])
            return (x,)

        return apply

    def capture(k):
        def apply(mod, args, out):
            writes[k] = arr(out[n:, -1])

        return apply

    for i, layer in enumerate(tail.layers):
        outputs[i].register_forward_pre_hook(pre(i))
        outputs[i].register_forward_hook(capture(2 * i))
        layer.mlp.register_forward_hook(capture(2 * i + 1))

    def final(mod, args):
        writes[4] = arr(args[0][n:, -1])

    tail.norm.register_forward_pre_hook(final)
    batches = []
    n = 8
    for start in range(0, 128, n):
        idx = [pid.index(p) for p in test[start : start + n]]
        z = torch.cat([r[idx] for r in rows]).to(DEV)
        inputs, writes = {}, {}
        which = -1
        logits = model(z, w)
        tops = logits.argmax(-1).cpu().numpy().reshape(2, n).T
        clean = writes.copy()
        x = clean[4]
        noop = True
        for which in [0, 1]:
            sl = slice(None)
            assert torch.equal(model(z, w), logits)
            assert np.array_equal(writes[4], x)
        noop = False
        heads = []
        for j in range(32):
            which, h = divmod(j, 16)
            sl = slice(128 * h, 128 * (h + 1))
            model(z, w)
            delta = (inputs[which][n:, sl] - inputs[which][:n, sl]) @ wo[which][:, sl].T
            y = x - delta
            states = [x, y]
            for k in [1, 2, 3] if which == 0 else [3, None, None]:
                if k is not None:
                    y = y + (writes[k] - clean[k])
                states.append(y)
            states.append(writes[4])
            # x, direct-only, +same MLP, +later attention, +later MLP, actual
            states = np.stack(states, axis=1)
            heads.append(np.stack([dot(states), rms(states)], axis=-1))
        batches.append((tops, np.stack(heads, axis=1)))
        torch.mps.empty_cache()
        print(seed, start + n, flush=True)
    tops, states = [np.concatenate(t) for t in zip(*batches)]
    good = (tops == [b, a]).all(1)
    print("switch", good.sum(), flush=True)
    np.savez_compressed(
        f"data/s{seed}.npz",
        states=states,
        tops=tops,
        ab=[a, b],
        pid=test,
        adapter=digest,
        noop_max=0,
        switch=good,
    )
    assert good.mean() >= 0.90


if __name__ == "__main__":
    measure(int(sys.argv[1]))
