# Vera: bpda_s0 random control with the box's 50 draws, my code, LoRA MERGED into bf16 weights (as the box audit ships).
import json, sys, os, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vera_tail import Tail, Cache, eval_sets
P = '/Users/esben/work/oracle-1129-bpda-head-audit/vera-wt/projects/probe-switch-bpda-audit'
cache = Cache('/Users/esben/work/oracle-1128-score-gaming-law/kran-research/projects/probe-switch-score-gaming/raw/step2/Qwen3-1.7B/compile_C')
run = sys.argv[1]
K = json.load(open(f'{P}/data/kaudit/{run}.json')); tc = K['test_cut']
keys = [k for k in sorted(tc) if k.startswith('rand8_')]
ev = eval_sets(Tail(f'{P}/data/adapters/{run}_adapter.pt'), cache, K['test_ids'], {k: tc[k]['heads'] for k in keys} | {'id': [], 'k8': tc['greedy_T1_k8']['heads']})
t = [ev[k]['strict'] for k in keys]; s = [tc[k]['strict32'] for k in keys]
out = {'run': run, 'mode': 'merged bf16 (VERA_LORA_SEP unset)', 'R8_mine': st.median(t), 'R8_box': st.median(s), 'cells_within_2': sum(abs(a - b) <= 2 / 128 for a, b in zip(t, s)),
       'max_diff': max(abs(a - b) for a, b in zip(t, s)), 'S0': ev['id']['strict'], 'S8': ev['k8']['strict']}
print(out); json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f'r8_merged_{run}.json'), 'w'), indent=1)
