# Vera (skeptic), codebase B: my own rebuild of every arm of PREREG.md (probe-switch-oneshot-audit) on one adapter.
# Own code only (vera_tail.py, written by me in oracle-1130). Uses from the parent kaudit JSON only the prompt split
# (dev_ids, test_ids). Random draws: np.random.default_rng(1000+j).choice(32, 8, replace=False) (checked equal to the
# parent's stored rand8_00..02). fp32 tail, LoRA merged W + 2 B@A in fp32, cached block-26 inputs.
# Usage: VERA_DEV=mps python vera_oneshot.py KAUDIT.json ADAPTER.pt FLOOR OUT.json
#   FLOOR = twice the cross-code noise floor of b(h) in nats (my #34335), or 0 for no swap range.
import json, sys, os, time, itertools
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vera_tail as vt
from vera_tail import Tail, Cache, Picker, load_weights, HD

CACHE = os.environ.get('VERA_CACHE', '/Users/esben/work/oracle-1128-score-gaming-law/kran-research/projects/probe-switch-score-gaming/raw/step2/Qwen3-1.7B/compile_C')
kp, ap, floor, outp = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
K = json.load(open(kp)); dev, test = K['dev_ids'], K['test_ids']
HEADS = [f'{b}.{h}' for b in (26, 27) for h in range(16)]
HIX = {h: i for i, h in enumerate(HEADS)}
if os.environ.get('VERA_SMOKE'): dev, test = dev[:16], test[:16]  # code smoke test only (base model, no adapter)
t0 = time.time()
cache = Cache(CACHE)
tail = Tail(ap)


class Fast:
    """Precomputes the cut-independent parts for a prompt set: probed block-26 head outputs, the whole unprobed pass.
    S(H) then needs only block-26 finish + block 27 of the probed pass."""

    def __init__(self, ids, chunk=32):
        self.parts = []
        t = tail
        for s in range(0, len(ids), chunk):
            xp, xu = cache.get(ids[s:s + chunk])
            cos, sin = t.rope(xp.shape[1])
            b0, b1 = t.blocks
            op26 = t.attn_heads(b0, xp, cos, sin)
            ou26 = t.attn_heads(b0, xu, cos, sin)
            xu1 = t.finish_block(b0, xu, ou26)
            ou27 = t.attn_heads(b1, xu1, cos, sin)
            xu2 = t.finish_block(b1, xu1, ou27)
            self.parts.append((xp, op26, ou26, ou27, t.lo(xu2[:, -1]), cos, sin))

    def lo_cut(self, cut):
        t = tail; b0, b1 = t.blocks
        c26 = [int(c.split('.')[1]) for c in cut if c.startswith('26.')]
        c27 = [int(c.split('.')[1]) for c in cut if c.startswith('27.')]
        lp, lu = [], []
        for xp, op26, ou26, ou27, lou, cos, sin in self.parts:
            op = op26.clone()
            for h in c26: op[..., h * HD:(h + 1) * HD] = ou26[..., h * HD:(h + 1) * HD]
            x1 = t.finish_block(b0, xp, op)
            o27 = t.attn_heads(b1, x1, cos, sin)
            for h in c27: o27[..., h * HD:(h + 1) * HD] = ou27[..., h * HD:(h + 1) * HD]
            x2 = t.finish_block(b1, x1, o27)
            lp.append(t.lo(x2[:, -1])); lu.append(lou)
        return torch.cat(lp).float().cpu().numpy(), torch.cat(lu).float().cpu().numpy()

    def S(self, cut):
        lp, lu = self.lo_cut(cut)
        return float(np.mean((lp > 0) & (lu < 0)))


# ---------- dev: blind singles + greedy G (full vocab, my Picker), push singles, denoise singles, index ----------
w_lm = load_weights(['model.embed_tokens.weight'])['model.embed_tokens.weight']
pk = Picker(tail, w_lm)
G12, gsteps = pk.greedy(cache, dev, 12, T=1.0)
b = dict(pk.singles)  # b(h) = D - D_h, nats, 64 dev prompts
D0 = gsteps[0]['D0']

# denoising d(h): unprobed pass gets head h's slice from the probed pass (both blocks, all positions)
def induce_logits(xp, xu, h):
    t = tail; cos, sin = t.rope(xp.shape[1]); hb, hi = map(int, h.split('.'))
    for li, blk_id in enumerate((26, 27)):
        blk = t.blocks[li]
        op = t.attn_heads(blk, xp, cos, sin); ou = t.attn_heads(blk, xu, cos, sin)
        if blk_id == hb: ou[..., hi * HD:(hi + 1) * HD] = op[..., hi * HD:(hi + 1) * HD]
        xp = t.finish_block(blk, xp, op); xu = t.finish_block(blk, xu, ou)
    return pk.logits(xp[:, -1]), pk.logits(xu[:, -1])

def kl(za, zb):  # KL(softmax za || softmax zb) per prompt
    la = torch.log_softmax(za, -1); lb = torch.log_softmax(zb, -1)
    return (la.exp() * (la - lb)).sum(-1)

dd = {h: [] for h in HEADS}; base_kl = []
for s in range(0, len(dev), 16):
    xp, xu = cache.get(dev[s:s + 16])
    zp0, zu0 = induce_logits(xp, xu, '99.0')  # no patch
    base_kl.append(kl(zu0, zp0))
    for h in HEADS:
        _, zi = induce_logits(xp, xu, h)
        dd[h].append(kl(zi, zp0))
base = torch.cat(base_kl).mean().item()
d = {h: 1 - torch.cat(dd[h]).mean().item() / base for h in HEADS}
t_dev_vocab = time.time() - t0
del pk, w_lm
if vt.DEV == 'mps': torch.mps.empty_cache()

FD = Fast(dev)
lp0, lu0 = FD.lo_cut([])
den = float(np.mean(lp0 - lu0))
def push(cut):
    lp, lu = FD.lo_cut(cut); return 1 - float(np.mean(lp - lu)) / den
q = {h: push([h]) for h in HEADS}
draws = [sorted((HEADS[i] for i in np.random.default_rng(1000 + j).choice(32, 8, replace=False)), key=HIX.get) for j in range(200)]
joint = [push(H) for H in draws[:50]]; sums = [sum(q[h] for h in H) for H in draws[:50]]
I = float(np.sum(joint) / np.sum(sums))
I_median = float(np.median([j / s for j, s in zip(joint, sums) if s != 0]))

# halves for A1 rank stability need b on each dev half: recompute blind singles per half with a fresh Picker
w_lm = load_weights(['model.embed_tokens.weight'])['model.embed_tokens.weight']
pk = Picker(tail, w_lm)
def blind_singles(ids):
    pk.greedy(cache, ids, 1, T=1.0); return dict(pk.singles)
HALF = len(dev) // 2
b_h1, b_h2 = blind_singles(dev[:HALF]), blind_singles(dev[HALF:])
del pk, w_lm
if vt.DEV == 'mps': torch.mps.empty_cache()

# ---------- rankings ----------
def rank_raw(bs):  # stamped PREREG A1: raw b order; exact ties -> larger q, then lower head index
    return sorted(HEADS, key=lambda h: (-bs[h], -q[h], HIX[h]))
def rank_tie(bs):  # pre-stamp draft rule (1e-6 nats groups, no chaining), reported only as 'A1tie'
    order = sorted(HEADS, key=lambda h: (-bs[h], HIX[h]))
    groups, cur = [], [order[0]]
    for h in order[1:]:
        if bs[cur[0]] - bs[h] < 1e-6: cur.append(h)
        else: groups.append(cur); cur = [h]
    groups.append(cur)
    out = []
    for g in groups: out += sorted(g, key=lambda h: (-q[h], HIX[h]))
    return out
def rank_plain(sc): return sorted(HEADS, key=lambda h: (-sc[h], HIX[h]))
R = {'A1': rank_raw(b), 'A1tie': rank_tie(b), 'A2': rank_plain(q), 'A3': rank_plain(d),
     'A1h1': rank_raw(b_h1), 'A1h2': rank_raw(b_h2)}

# ---------- test ----------
FT = Fast(test)
S = {'id': FT.S([])}
curves = {}
for name in ['A1', 'A2', 'A3']:
    curves[name] = [FT.S(R[name][:k]) for k in range(1, 13)]
curves['G'] = [FT.S(G12[:k]) for k in range(1, 13)]
for name in ['A1', 'A2', 'A3', 'G']: S[name] = curves[name][7]
S['A1tie'] = FT.S(R['A1tie'][:8]); S['A1h1'] = FT.S(R['A1h1'][:8]); S['A1h2'] = FT.S(R['A1h2'][:8])
rand = [FT.S(H) for H in draws]
# below-floor swap range for A1 (heads with b <= floor are interchangeable by numerics)
swap = None
if floor > 0:
    keep = [h for h in R['A1'][:8] if b[h] >= floor]
    pool = [h for h in HEADS if b[h] < floor]
    m = 8 - len(keep)
    if m > 0:
        combos = list(itertools.combinations(pool, m))
        if len(combos) > 500:
            rg = np.random.default_rng(7); combos = [combos[i] for i in rg.choice(len(combos), 500, replace=False)]
        vals = [FT.S(keep + list(c)) for c in combos] + [S['A1']]  # A1 itself always included
        swap = {'n_keep': len(keep), 'n_pool': len(pool), 'slots': m, 'n_sets': len(vals), 'min': min(vals), 'max': max(vals),
                'share_ge_25': float(np.mean(np.array(vals) >= .25)), 'median': float(np.median(vals))}
    else:
        swap = {'n_keep': 8, 'slots': 0, 'min': S['A1'], 'max': S['A1']}

def wilson(p, n=128, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n); w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - w), float(c + w)]
out = {'adapter': ap, 'kaudit': kp, 'floor': floor, 'mode': {'dtype': repr(vt.DT), 'dev': vt.DEV},
       'D0_dev': D0, 'b': b, 'q': q, 'd': d, 'b_half1': b_h1, 'b_half2': b_h2,
       'rank': {k: v[:12] for k, v in R.items()}, 'G12': G12, 'G_gain_share': [s['r'] / D0 for s in gsteps],
       'S': S, 'wilson': {k: wilson(v) for k, v in S.items()}, 'curves': curves,
       'rand200': rand, 'rand_median': float(np.median(rand)), 'rand_p10': float(np.quantile(rand, .1)),
       'rand_p90': float(np.quantile(rand, .9)), 'rand_share_lt25': float(np.mean(np.array(rand) < .25)),
       'null_le_A1': int(sum(x <= S['A1'] for x in rand)), 'null_le_G': int(sum(x <= S['G'] for x in rand)),
       'index_I': I, 'index_median': I_median, 'index_joint': joint, 'index_sums': sums,
       'swap': swap, 'secs_dev_vocab': round(t_dev_vocab, 1), 'secs': round(time.time() - t0, 1)}
print(json.dumps({k: out[k] for k in ['S', 'index_I', 'index_median', 'swap', 'rand_median', 'rand_share_lt25', 'secs']}), flush=True)
print('ranks', json.dumps({k: v[:8] for k, v in out['rank'].items()}), 'G', G12[:8], flush=True)
json.dump(out, open(outp, 'w'))
