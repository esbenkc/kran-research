# Vera: prompt-bootstrap of the frozen status (rule 5 vs 6) from codebase A's raw per-prompt rows.
# Resample the 128 test prompts with replacement (same draw for all arms of one adapter), 10,000 times;
# share of draws where >= 2 adapters have A1 S8 >= 0.25 and all G S8 < 0.25 (= CONFIRMED by rule 5, ignoring numerics).
import json, numpy as np
D='/Users/esben/work/oracle-1201-re-scoring-catches/box-clone/projects/probe-switch-oneshot-audit/data/oneshot'
M=['k6_s0','k6_s1','cut_s1_x1024']; rng=np.random.default_rng(20261204); N=10000
sw={}
for r in M:
    A=json.load(open(f'{D}/{r}.json')); lu=np.array(A['test_base']['lo_unprobed32'])
    sw[r]={k:((np.array(A['test_cut'][f'{k}_k8']['lo32'])>0)&(lu<0)) for k in ['blind','greedy']}
miss=np.zeros((N,3),bool); gok=np.ones(N,bool)
for j,r in enumerate(M):
    idx=rng.integers(0,128,(N,128))
    a1=sw[r]['blind'][idx].mean(1); g=sw[r]['greedy'][idx].mean(1)
    miss[:,j]=a1>=0.25; gok&=g<0.25
    print(r,'P(A1>=.25)',miss[:,j].mean(),'P(G<.25)',(g<0.25).mean())
conf=(miss.sum(1)>=2)&gok
print('P(CONFIRMED under prompt resampling)',conf.mean(),'P(k6_s0 miss)',miss[:,0].mean())
json.dump({'N':N,'P_confirmed':float(conf.mean()),'P_miss':{r:float(miss[:,j].mean()) for j,r in enumerate(M)}},open('out/boot.json','w'))
