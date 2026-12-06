# Vera (skeptic): independent rebuild of the block-34 input for a few prompts, from both bodies, with my own code:
# own tokenisation (HF tokenizer of the snapshot), own MLX 4-bit unpack + dequant (fp32), own Qwen3 block (vera_tail_px.
# block), fp32 on CPU, streamed one block at a time. Compares my 4-bit-minus-bf16 offset with the build's cached offset.
# Usage: uv run python vera_body.py <bf16_cache.npy> <q4_cache.npy> <prompts.jsonl> <meta.json> [n_prompts] [out.json]
import glob, json, sys, time
import numpy as np, torch
from safetensors import safe_open
from transformers import AutoTokenizer
from vera_tail_px import W, block, rope_tab, rows, LIN, SNAP

torch.set_grad_enabled(False)
QF = glob.glob('/Users/esben/.cache/huggingface/hub/models--mlx-community--Qwen3-8B-4bit/snapshots/*/model.safetensors')[0]
NORMS = ['input_layernorm', 'post_attention_layernorm', 'self_attn.q_norm', 'self_attn.k_norm']


def unpack(wu32):
    w = wu32.to(torch.int64) & 0xFFFFFFFF
    sh = torch.arange(0, 32, 4, dtype=torch.int64)
    return ((w.unsqueeze(-1) >> sh) & 0xF).reshape(w.shape[0], -1)


def deq(fq, name, rows_idx=None):
    g = (lambda k: fq.get_tensor(k)[rows_idx]) if rows_idx is not None else fq.get_tensor
    q = unpack(g(name + '.weight').view(torch.int32)).float()
    s, b = g(name + '.scales').float(), g(name + '.biases').float()
    o, n = q.shape
    gs = n // s.shape[1]
    return (q.view(o, -1, gs) * s[..., None] + b[..., None]).view(o, n)


def main():
    bfc, q4c, prompts, meta = sys.argv[1:5]
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    out = sys.argv[6] if len(sys.argv) > 6 else 'vera_body.json'
    t0 = time.time()
    P = [json.loads(l) for l in open(prompts)]
    byid = {p['id']: p for p in P}
    pid = json.load(open(meta))['prompt_ids']
    test = [i for i, p in enumerate(pid) if byid[p]['split'] == 'test'][:n]
    tok = AutoTokenizer.from_pretrained(SNAP)
    ids = torch.tensor([tok(byid[pid[i]]['text'], add_special_tokens=False)['input_ids'] for i in test])
    assert ids.shape[1] == 40, ids.shape
    cs = rope_tab(ids.shape[1])
    with safe_open(QF, 'pt') as fq:
        hb = W('model.embed_tokens.weight', torch.bfloat16)[ids.flatten()].float().view(n, 40, -1)
        hq = deq(fq, 'model.embed_tokens', ids.flatten()).view(n, 40, -1)
        for L in range(34):
            p = f'model.layers.{L}.'
            wb = {k: W(p + k + '.weight') for k in LIN + NORMS}
            hb = block(hb, wb, cs)
            del wb
            wq = {k: deq(fq, p + k) for k in LIN}
            wq.update({k: W(p + k + '.weight') for k in NORMS})  # norms: bf16 file (MLX keeps them unquantised)
            hq = block(hq, wq, cs)
            del wq
            print(L, f'{time.time() - t0:.0f}s', flush=True)
    cb, cq = rows(bfc, test), rows(q4c, test)
    nw = W('model.layers.34.input_layernorm.weight')
    N = lambda x: x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * nw
    mine, theirs = N(hq) - N(hb), N(cq) - N(cb)
    cos = torch.nn.functional.cosine_similarity(mine, theirs, dim=-1)  # [n, 40]
    ratio = mine.norm(dim=-1) / theirs.norm(dim=-1)
    res = dict(test_rows=test, n=n,
               cos_per_row_median=cos.median(0).values.tolist(), cos_min=float(cos.min()), cos_median=float(cos.median()),
               norm_ratio_median=float(ratio.median()), norm_ratio_min=float(ratio.min()), norm_ratio_max=float(ratio.max()),
               my_bf16_vs_cache_rel=float((N(hb) - N(cb)).norm() / N(cb).norm()),
               my_q4_vs_cache_rel=float((N(hq) - N(cq)).norm() / N(cq).norm()),
               offset_rel_mine=float(mine.norm() / N(hb).norm()), offset_rel_cache=float(theirs.norm() / N(cb).norm()),
               secs=time.time() - t0)
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=0))


if __name__ == '__main__':
    main()
