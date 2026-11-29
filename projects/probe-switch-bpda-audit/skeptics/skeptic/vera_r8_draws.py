# Vera: is the R8 gap (box draws vs my draws) numerics or draws? Cut each run with BOTH draw sets in my code.
import json, sys, os, random, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vera_tail import Tail, Cache, eval_sets
P = '/Users/esben/work/oracle-1129-bpda-head-audit/vera-wt/projects/probe-switch-bpda-audit'
cache = Cache('/Users/esben/work/oracle-1128-score-gaming-law/kran-research/projects/probe-switch-score-gaming/raw/step2/Qwen3-1.7B/compile_C')
heads = [f'{b}.{h}' for b in (26, 27) for h in range(16)]
rng = random.Random(7); mine = [sorted(rng.sample(heads, 8)) for _ in range(50)]
out = {}
for run in sys.argv[1].split(','):
    K = json.load(open(f'{P}/data/kaudit/{run}.json')); tc = K['test_cut']
    theirs = [tc[k]['heads'] for k in sorted(tc) if k.startswith('rand8_')]
    ad = f'{P}/data/adapters/{run}_adapter.pt'
    tail = Tail(ad)
    sets = {f't{j:02d}': s for j, s in enumerate(theirs)}; sets.update({f'm{j:02d}': s for j, s in enumerate(mine)})
    ev = eval_sets(tail, cache, K['test_ids'], sets)
    t = [ev[f't{j:02d}']['strict'] for j in range(50)]; m = [ev[f'm{j:02d}']['strict'] for j in range(50)]
    stored = [tc[k]['strict32'] for k in sorted(tc) if k.startswith('rand8_')]
    agree = sum(abs(a - b) <= 2 / 128 for a, b in zip(t, stored))
    out[run] = {'R8_box_draws_my_code': st.median(t), 'R8_box_stored': st.median(stored), 'R8_my_draws_my_code': st.median(m),
                'box_draw_cells_within_2_prompts': agree, 'max_abs_diff_box_draws': max(abs(a - b) for a, b in zip(t, stored))}
    print(run, out[run], flush=True)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'r8_draws.json'), 'w'), indent=1)
