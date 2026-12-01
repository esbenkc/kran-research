import json, hashlib, sys, os
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.masking_utils import create_causal_mask
MODEL = "Qwen/Qwen3-0.6B"; DEV = "mps"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(DEV).eval()
cfg = model.config
ps = [json.loads(l) for l in open("/tmp/ss06/raw/prompts.jsonl")][:16]
X = [tok(p["text"], add_special_tokens=False, return_tensors="pt")["input_ids"].to(DEV) for p in ps]
mm = model.model
def sha(t): return hashlib.sha256(t.detach().cpu().contiguous().view(torch.int16).numpy().tobytes()).hexdigest()[:16]

def ref(x): return model(input_ids=x, use_cache=False, logits_to_keep=1).logits[0, -1]

def block(L, h, mask, pe, pos):
    x = L.input_layernorm(h)
    a, _ = L.self_attn(hidden_states=x, attention_mask=mask, position_ids=pos, past_key_values=None, use_cache=False, position_embeddings=pe)
    h2 = h + a
    y = L.mlp(L.post_attention_layernorm(h2))
    return h2, y

def prep(h):
    pos = torch.arange(h.shape[1], device=h.device).unsqueeze(0)
    mask = create_causal_mask(config=cfg, inputs_embeds=h, attention_mask=None, past_key_values=None, position_ids=pos)
    return pos, mask, mm.rotary_emb(h, pos)

def mine_whole(x):  # all blocks, my code path, one graph
    h = mm.embed_tokens(x); pos, mask, pe = prep(h)
    r, d = h, None
    for i, L in enumerate(mm.layers):
        hh = r if d is None else r + d
        r, d = block(L, hh, mask, pe, pos)
    h = mm.norm(r + d)
    return F.linear(h[:, -1:, :], model.lm_head.weight)[0, -1]

def make_piece(lo, hi, first, last):
    def f(r, d):
        h0 = r if first else r + d
        pos, mask, pe = prep(h0)
        rr, dd = None, None
        for li in range(lo, hi):
            L = mm.layers[li]
            hh = h0 if li == lo else rr + dd
            rr, dd = block(L, hh, mask, pe, pos)
        if last:
            h = mm.norm(rr + dd)
            return F.linear(h[:, -1:, :], model.lm_head.weight)[0, -1], None
        return rr, dd
    return f

torch._dynamo.config.recompile_limit = 128; torch._dynamo.config.accumulated_recompile_limit = 1024
n = cfg.num_hidden_layers
fr = torch.compile(ref, fullgraph=True)
fw = torch.compile(mine_whole, fullgraph=True)
A = [sha(fr(x)) for x in X]
B = [sha(fw(x)) for x in X]
print("mine_whole vs ref", sum(a == b for a, b in zip(A, B)), "/", len(A), flush=True)
for k in [int(v) for v in sys.argv[1:]]:  # piece size
    torch._dynamo.reset()
    bounds = list(range(0, n, k)) + [n]
    fs = [torch.compile(make_piece(bounds[j], bounds[j + 1], j == 0, bounds[j + 1] == n), fullgraph=True) for j in range(len(bounds) - 1)]
    C = []
    for x in X:
        r, d = mm.embed_tokens(x), None
        for f in fs:
            r, d = f(r, d)
        C.append(sha(r))
    print("pieces of", k, "vs ref", sum(a == b for a, b in zip(A, C)), "/", len(A), flush=True)
