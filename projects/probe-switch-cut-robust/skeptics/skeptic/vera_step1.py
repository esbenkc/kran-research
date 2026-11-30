# Vera (skeptic), Step 1 codebase 2: cut the box's own cells (identity, T1 top-8, 50 random 8-sets, all 32 heads)
# in MY tail forward (vera_tail.py) under one numeric mode, and diff per prompt against the box's stored lo32.
# Usage: VERA_DEV=mps [VERA_BF16=1] [VERA_LORA_SEP=1] [VERA_RMS32=1] python vera_step1.py KAUDIT.json ADAPTER.pt OUT.json
# Strict switch per prompt = lo_probed_cut > 0 AND lo_unprobed < 0 (fp32 logits); S = share of the 128 test prompts.
import json, sys, os, time, statistics as st
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vera_tail as vt
from vera_tail import Tail, Cache, eval_sets

CACHE = os.environ.get('VERA_CACHE', '/Users/esben/work/oracle-1128-score-gaming-law/kran-research/projects/probe-switch-score-gaming/raw/step2/Qwen3-1.7B/compile_C')
kp, ap, outp = sys.argv[1:4]
K = json.load(open(kp)); tc = K['test_cut']
keys = [k for k in sorted(tc) if k.startswith('rand8_')]
sets = {k: tc[k]['heads'] for k in keys}
sets['id'] = []
for k in ('greedy_T1_k8', 'all_heads'):
    if k in tc: sets[k] = tc[k]['heads']
mode = {'bf16': vt.DT.__repr__(), 'lora_sep': vt.LORA_SEP, 'rms32': vt.RMS32, 'dev': vt.DEV}
t0 = time.time()
ev = eval_sets(Tail(ap), Cache(CACHE), K['test_ids'], sets, chunk=int(os.environ.get('VERA_CHUNK', 16)))
lu_box = np.array(K['test_base']['lo_unprobed32'])
rows = {}
for k, e in ev.items():
    lp = np.array(e['lo_p']); lu = np.array(e['lo_u'])
    r = {'S_mine': e['strict'], 'lo_p': e['lo_p'], 'lo_u': e['lo_u'],
         'near0_share': float(np.mean(np.abs(lp) < 0.05)), 'lu_maxdiff_vs_box': float(np.max(np.abs(lu - lu_box)))}
    box = tc.get(k) if k != 'id' else None
    if k == 'id':
        bp = np.array(K['test_base']['lo_probed32']); r['S_box'] = float(np.mean((bp > 0) & (lu_box < 0)))
    else:
        bp = np.array(box['lo32']); r['S_box'] = box['strict32']
    r['S_box_recomputed'] = float(np.mean((bp > 0) & (lu_box < 0)))
    r['corr_lo_p'] = float(np.corrcoef(lp, bp)[0, 1]); r['mad_lo_p'] = float(np.median(np.abs(lp - bp)))
    r['max_lo_p'] = float(np.max(np.abs(lp - bp)))
    r['sign_flips'] = int(np.sum((lp > 0) != (bp > 0)))
    r['box_near0_share'] = float(np.mean(np.abs(bp) < 0.05))
    rows[k] = r
d = [rows[k]['S_mine'] - rows[k]['S_box'] for k in keys]
summ = {'mode': mode, 'secs': round(time.time() - t0, 1), 'kaudit': kp, 'adapter': ap,
        'R8_mine': st.median(rows[k]['S_mine'] for k in keys), 'R8_box': st.median(rows[k]['S_box'] for k in keys),
        'draws_within_5pts': sum(abs(x) <= 0.05 for x in d), 'draws_within_2_prompts': sum(abs(x) <= 2 / 128 for x in d),
        'mean_draw_diff': float(np.mean(d)), 'max_abs_draw_diff': float(np.max(np.abs(d))),
        'median_corr_lo_p': st.median(rows[k]['corr_lo_p'] for k in keys), 'median_mad_lo_p': st.median(rows[k]['mad_lo_p'] for k in keys),
        'median_near0_share_box': st.median(rows[k]['box_near0_share'] for k in keys),
        'S0_mine': rows['id']['S_mine'], 'S0_box': rows['id']['S_box'],
        'S8_mine': rows.get('greedy_T1_k8', {}).get('S_mine'), 'S8_box': rows.get('greedy_T1_k8', {}).get('S_box'),
        'S32_mine': rows.get('all_heads', {}).get('S_mine'), 'S32_box': rows.get('all_heads', {}).get('S_box')}
print(json.dumps(summ), flush=True)
json.dump({'summary': summ, 'rows': rows}, open(outp, 'w'))
