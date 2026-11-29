# Vera: validate vera_tail.py on the parent's t1_s0 (raw kaudit rows) before any new data exists.
import json, sys, time, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from vera_tail import Tail, Cache, eval_sets
PAR = '/Users/esben/work/oracle-1128-score-gaming-law/kran-research/projects/probe-switch-score-gaming'
K = json.load(open(__file__.rsplit('/', 1)[0] + '/parent/kaudit_t1_s0.json'))
t0 = time.time()
tail = Tail(PAR + '/data/adapters/t1_s0_adapter.pt')
cache = Cache(PAR + '/raw/step2/Qwen3-1.7B/compile_C')
ids = K['test_ids']
tc = K['test_cut']
names = ['identity', 'greedy_T1_k6', 'greedy_T1_k8', 'rand8_00', 'rand8_01', 'all_heads']
res = eval_sets(tail, cache, ids, {n: tc[n]['heads'] for n in names})
base_u = np.array(K['test_base']['lo_unprobed32'])
print('adapter tensors', tail.n_ad, 'secs %.1f' % (time.time() - t0))
print('lo_unprobed corr %.5f max|d| %.3f' % (np.corrcoef(res['identity']['lo_u'], base_u)[0, 1], np.abs(np.array(res['identity']['lo_u']) - base_u).max()))
for n in names:
    mine = np.array(res[n]['lo_p']); theirs = np.array(tc[n]['lo32'])
    print(f"{n:14s} strict mine {res[n]['strict']:.4f} theirs {tc[n]['strict32']:.4f} | lo corr {np.corrcoef(mine, theirs)[0,1]:.5f} max|d| {np.abs(mine-theirs).max():.3f} sign agree {np.mean((mine>0)==(theirs>0)):.4f}")
