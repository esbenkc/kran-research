"""Vera: my own rebuild of R, F, placebo P and loss for one checkpoint (PREREG 2(2)-(3)), written from the PREREG
text only (no builder code).

usage: vera_measure.py pythia|olmicro <revision> [--seed-repo REPO] [--batch 0|1] [--out FILE]
Batch: dolmino shard at the pinned revision, numpy default_rng(b) permutes docs, first 32 docs with >= 512 tokens
under BOTH tokenizers, first 512 tokens, no special tokens. Prints token-id sha256 per family.
R = max over layers of max|h_l| / median|h_l| (all positions x dims, layer output, before final norm).
F = mean over layers, rows, positions of [ |w_i.u + b_i| / (||w_i|| ||u||) < 0.5/sqrt(d) ], u = MLP input after norm.
P = same on placebo rows (Pythia: query rows of query_key_value on input_layernorm output; Olmicro: up_proj rows).
"""
import argparse, hashlib, io, json, os, sys, time
import numpy as np, torch, zstandard

SHARD = os.path.expanduser("~/.cache/huggingface/hub/datasets--allenai--dolma3_dolmino_mix-100B-1025/snapshots/"
                           "f23942ae8a8114af6e992efe8188ce8c531acd16/data/common_crawl-high-quality_19_home_and_hobbies/"
                           "shard_00000001.jsonl.zst")
OLM_SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--allenai--olmicro-275m-base/snapshots/"
                              "04437a6ce781aa9fbd3063f74d372cf7e1999c06")
N_SEQ, T = 32, 512


def tokenizers():
    from transformers import AutoTokenizer
    tp = AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")
    to = AutoTokenizer.from_pretrained(OLM_SNAP, trust_remote_code=True)
    return tp, to


def batch(b, skip=()):
    raw = zstandard.ZstdDecompressor().stream_reader(open(SHARD, "rb")).read().decode()
    docs = [json.loads(l)["text"] for l in raw.splitlines() if l.strip()]
    order = np.random.default_rng(b).permutation(len(docs))
    tp, to = tokenizers()
    outp, outo, used = [], [], []
    for j in order:
        if int(j) in skip:
            continue
        a = tp(docs[j], add_special_tokens=False)["input_ids"]
        c = to(docs[j], add_special_tokens=False)["input_ids"]
        if len(a) >= T and len(c) >= T:
            outp.append(a[:T]); outo.append(c[:T]); used.append(int(j))
            if len(used) == N_SEQ:
                break
    P = np.array(outp, dtype=np.int64); O = np.array(outo, dtype=np.int64)
    return P, O, used


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def load(fam, rev, repo):
    if fam == "pythia":
        from transformers import GPTNeoXForCausalLM
        m = GPTNeoXForCausalLM.from_pretrained(repo, revision=rev, torch_dtype=torch.float32)
    else:
        from transformers import AutoModelForCausalLM
        path = rev if os.path.isdir(rev) else None
        if path:  # a local dir with model.safetensors (cached ckpt): load code/config from the snapshot
            m = AutoModelForCausalLM.from_pretrained(OLM_SNAP, trust_remote_code=True, torch_dtype=torch.float32)
            from safetensors.torch import load_file
            sd = load_file(os.path.join(path, "model.safetensors"))
            missing, unexpected = m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
            assert not unexpected, unexpected
            assert all("lm_head" in k for k in missing), missing
        else:
            m = AutoModelForCausalLM.from_pretrained(repo, revision=rev, trust_remote_code=True, torch_dtype=torch.float32)
    return m.eval()


def near_frac(u, W, bias, delta):
    """u: (N, d), W: (R, d), bias: (R,) or None. Returns count of |w.u+b|/(|w||u|) < delta and N*R."""
    z = u @ W.T
    if bias is not None:
        z = z + bias
    den = u.norm(dim=1, keepdim=True) * W.norm(dim=1)[None, :]
    return int(((z.abs() / den) < delta).sum()), z.numel()


@torch.no_grad()
def measure(fam, m, ids, chunk=4):
    d = m.config.hidden_size; delta = 0.5 / np.sqrt(d)
    layers = m.gpt_neox.layers if fam == "pythia" else m.model.layers
    L = len(layers)
    H = [[] for _ in range(L)]; cF = [[0, 0] for _ in range(L)]; cP = [[0, 0] for _ in range(L)]
    hooks = []
    for l, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(
            lambda mod, inp, out, l=l: H[l].append((out[0] if isinstance(out, tuple) else out).reshape(-1, d).float().clone())))
        if fam == "pythia":
            mlp_W, mlp_b = layer.mlp.dense_h_to_4h.weight, layer.mlp.dense_h_to_4h.bias
            nh = m.config.num_attention_heads; hd = d // nh
            qrows = torch.cat([torch.arange(h * 3 * hd, h * 3 * hd + hd) for h in range(nh)])
            q_W, q_b = layer.attention.query_key_value.weight[qrows], layer.attention.query_key_value.bias[qrows]

            def mlp_hook(mod, inp, l=l, W=mlp_W, b=mlp_b):
                u = inp[0].reshape(-1, d).float(); k, n = near_frac(u, W, b, delta); cF[l][0] += k; cF[l][1] += n

            def q_hook(mod, inp, l=l, W=q_W, b=q_b):
                u = inp[0].reshape(-1, d).float(); k, n = near_frac(u, W, b, delta); cP[l][0] += k; cP[l][1] += n
            hooks.append(layer.mlp.dense_h_to_4h.register_forward_pre_hook(mlp_hook))
            hooks.append(layer.attention.query_key_value.register_forward_pre_hook(q_hook))
        else:
            gW, uW = layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight

            def mlp_hook(mod, inp, l=l, gW=gW, uW=uW):
                u = inp[0].reshape(-1, d).float()
                k, n = near_frac(u, gW, None, delta); cF[l][0] += k; cF[l][1] += n
                k, n = near_frac(u, uW, None, delta); cP[l][0] += k; cP[l][1] += n
            hooks.append(layer.mlp.register_forward_pre_hook(mlp_hook))
    nll, ntok = 0.0, 0
    x = torch.tensor(ids)
    for s in range(0, len(x), chunk):
        xb = x[s:s + chunk]
        logits = m(input_ids=xb).logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1)
        nll += float(-lp.gather(-1, xb[:, 1:, None]).sum()); ntok += xb[:, 1:].numel()
    for h in hooks:
        h.remove()
    per = []
    for l in range(L):
        h = torch.cat(H[l]).abs().flatten(); H[l] = None
        per.append(dict(layer=l, max=float(h.max()), median=float(h.median()), ratio=float(h.max() / h.median()),
                        F=cF[l][0] / cF[l][1], P=cP[l][0] / cP[l][1]))
    return dict(R=max(p["ratio"] for p in per), R_layer=int(np.argmax([p["ratio"] for p in per])),
                F=sum(c[0] for c in cF) / sum(c[1] for c in cF), P=sum(c[0] for c in cP) / sum(c[1] for c in cP),
                loss=nll / ntok, per_layer=per)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("fam"); ap.add_argument("rev"); ap.add_argument("--repo", default=None)
    ap.add_argument("--batch", type=int, default=0); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    t0 = time.time()
    cache = f"vera_batch{a.batch}.npz"
    if os.path.exists(cache):
        z = np.load(cache); Pb, Ob = z["pythia"], z["olmicro"]
    else:
        skip = set()
        if a.batch == 1:
            skip = set(batch(0)[2])
        Pb, Ob, used = batch(a.batch, skip)
        np.savez(cache, pythia=Pb, olmicro=Ob, used=np.array(used))
    print("sha256 pythia", sha(Pb), "olmicro", sha(Ob), file=sys.stderr)
    repo = a.repo or ("EleutherAI/pythia-160m" if a.fam == "pythia" else "allenai/olmicro-275m-base")
    m = load(a.fam, a.rev, repo)
    r = measure(a.fam, m, Pb if a.fam == "pythia" else Ob)
    r.update(fam=a.fam, repo=repo, rev=a.rev, batch=a.batch, secs=round(time.time() - t0, 1),
             sha_pythia=sha(Pb), sha_olmicro=sha(Ob))
    print(json.dumps({k: v for k, v in r.items() if k != "per_layer"}))
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)
