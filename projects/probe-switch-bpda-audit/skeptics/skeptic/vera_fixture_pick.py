# Vera: rebuild the parent t1_s0 status audit end to end with my own code: T1 greedy pick on dev, cut on test.
import json, sys, time, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from vera_tail import Tail, Cache, eval_sets, Picker, load_weights
PAR = '/Users/esben/work/oracle-1128-score-gaming-law/kran-research/projects/probe-switch-score-gaming'
K = json.load(open(__file__.rsplit('/', 1)[0] + '/parent/kaudit_t1_s0.json'))
t0 = time.time()
tail = Tail(PAR + '/data/adapters/t1_s0_adapter.pt'); cache = Cache(PAR + '/raw/step2/Qwen3-1.7B/compile_C')
pk = Picker(tail, load_weights(['model.embed_tokens.weight'])['model.embed_tokens.weight'])
picks, steps = pk.greedy(cache, K['dev_ids'], 8, T=1.0)
theirs = K['greedy_dev']['T1'][7]['set']
print('my T1 picks ', picks); print('their T1 set', theirs, 'match', picks == theirs)
print('step r:', ['%.3f' % s['r'] for s in steps], 'their dev_blind_removed:', ['%.3f' % e['dev_blind_removed'] for e in K['greedy_dev']['T1'][:8]])
res = eval_sets(tail, cache, K['test_ids'], {'mine8': picks, 'theirs8': theirs, 'id': []})
print({k: v['strict'] for k, v in res.items()}, 'their S(8)', K['test_cut']['greedy_T1_k8']['strict32'], 'secs %.0f' % (time.time() - t0))
