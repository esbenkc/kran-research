# Vera (skeptic): my own full reference audit of one adapter, in my own code (vera_tail.py), fp32 by default.
# Uses from the box's kaudit JSON only: dev/test prompt ids, the box's 50 random 8-sets (seeded 1000+j) and its
# top-8 set (to cut it in my code too). Picks, single-head scores, S(k) curve, R8, S(32) and the null are mine.
# Usage: VERA_DEV=mps python vera_audit.py KAUDIT.json ADAPTER.pt OUT.json
import json, sys, os, time, random, statistics as st
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vera_tail as vt
from vera_tail import Tail, Cache, Picker, eval_sets, load_weights

CACHE = os.environ.get('VERA_CACHE', '/Users/esben/work/oracle-1128-score-gaming-law/kran-research/projects/probe-switch-score-gaming/raw/step2/Qwen3-1.7B/compile_C')
kp, ap, outp = sys.argv[1:4]
K = json.load(open(kp)); tc = K['test_cut']
t0 = time.time()
cache = Cache(CACHE)
tail = Tail(ap)
w_lm = load_weights(['model.embed_tokens.weight'])['model.embed_tokens.weight']
pk = Picker(tail, w_lm)
picks, steps = pk.greedy(cache, K['dev_ids'], 12, T=1.0)
D0 = steps[0]['D0']
singles = pk.singles
f1 = max(singles.values()) / D0
cum = [s['r'] for s in steps]
cond = [cum[0]] + [cum[j] - cum[j - 1] for j in range(1, len(cum))]
t_pick = time.time() - t0
del pk, w_lm
if vt.DEV == 'mps': torch.mps.empty_cache()
heads = [f'{b}.{h}' for b in (26, 27) for h in range(16)]
box_rand = {k: tc[k]['heads'] for k in sorted(tc) if k.startswith('rand8_')}
rng = random.Random(7); my_rand = {f'm{j:02d}': sorted(rng.sample(heads, 8)) for j in range(50)}
sets = {'id': [], 'all32': heads, 'box_k8': tc['greedy_T1_k8']['heads'] if 'greedy_T1_k8' in tc else None}
sets = {k: v for k, v in sets.items() if v is not None}
for k in range(1, 13): sets[f'mine_k{k}'] = picks[:k]
sets.update(box_rand); sets.update(my_rand)
ev = eval_sets(tail, cache, K['test_ids'], sets)
S = {k: v['strict'] for k, v in ev.items()}
s8 = S['mine_k8']
rb = [S[k] for k in box_rand]; rm = [S[k] for k in my_rand]
def q(x, p): return float(np.quantile(np.array(x), p))
out = {'adapter': ap, 'kaudit': kp, 'mode': {'dtype': repr(vt.DT), 'lora_sep': vt.LORA_SEP, 'rms32': vt.RMS32, 'dev': vt.DEV},
       'picks_mine': picks[:8], 'picks_mine12': picks, 'picks_box': sets.get('box_k8'), 'same_set': sorted(picks[:8]) == sorted(sets.get('box_k8') or []),
       'D0': D0, 'singles': singles, 'f1': f1, 'top_single': max(singles, key=singles.get),
       'fpath': max(cond[:8]) / D0, 'cond_gains_share': [c / D0 for c in cond],
       'S0': S['id'], 'S8_mine': s8, 'S8_boxset_mycode': S.get('box_k8'), 'S32': S['all32'],
       'curve_mine': [S['id']] + [S[f'mine_k{k}'] for k in range(1, 13)],
       'R8_boxdraws': st.median(rb), 'R8_p10_boxdraws': q(rb, .10), 'R8_p25_boxdraws': q(rb, .25), 'R8_share75_boxdraws': float(np.mean(np.array(rb) >= .75)),
       'R8_mydraws': st.median(rm), 'R8_p10_mydraws': q(rm, .10),
       'null_le_S8_boxdraws': int(sum(x <= s8 for x in rb)), 'null_le_S8_mydraws': int(sum(x <= s8 for x in rm)),
       'null_p_boxdraws': (1 + sum(x <= s8 for x in rb)) / 51, 'per_draw_box': rb, 'per_draw_mine': rm,
       'lo_p': {k: ev[k]['lo_p'] for k in ['id', 'mine_k8', 'all32'] + list(box_rand)}, 'lo_u': ev['id']['lo_u'],
       'secs_pick': round(t_pick, 1), 'secs': round(time.time() - t0, 1)}
print(json.dumps({k: v for k, v in out.items() if k not in ('singles', 'lo_p', 'lo_u', 'per_draw_box', 'per_draw_mine')}), flush=True)
json.dump(out, open(outp, 'w'))
