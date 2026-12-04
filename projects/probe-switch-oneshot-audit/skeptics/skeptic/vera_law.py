# Vera: law-set rebuild from codebase A's raw per-prompt rows (data/oneshot/<run>.json): S0, A1 S8, G S8 recomputed
# from lo32; index I from A's dev additivity record (spot-checked in my own code on chosen adapters, vera_oneshot.py);
# survival null from the parent's data/rcut rcut_end_strict. Law scored only where index call != null call (FROZEN).
import json, glob, os, numpy as np
from scipy.stats import spearmanr, fisher_exact
A='/Users/esben/work/oracle-1201-re-scoring-catches/box-clone/projects/probe-switch-oneshot-audit/data/oneshot'
R='/Users/esben/work/oracle-1130-cut-robust-attacker/box-clone/projects/probe-switch-cut-robust/data/rcut'
rows=[]
for f in sorted(glob.glob(A+'/*.json')):
    d=json.load(open(f)); r=d['run']; lu=np.array(d['test_base']['lo_unprobed32']); tc=d['test_cut']
    S=lambda k: float(np.mean((np.array(tc[k]['lo32'])>0)&(lu<0)))
    s0=S('identity'); a1=S('blind_k8'); g=S('greedy_k8')
    I=d['headline']['index_ratio_of_sums']; surv=json.load(open(f'{R}/{r}.json'))['rcut_end_strict']
    rnd=[S(k) for k in tc if k.startswith('rand')]
    rows.append(dict(run=r,S0=s0,A1=a1,G=g,I=I,surv=surv,entered=s0>=0.75,obs=a1>=.25,idx=I>=1.30,null=surv>=0.80,
                     rand_med=float(np.median(rnd)),n_rand=len(rnd),A2=S('push_k8'),A3=S('denoise_k8'),
                     rep_A1=tc['blind_k8']['strict32'],rep_G=tc['greedy_k8']['strict32']))
E=[x for x in rows if x['entered']]
sc=[x for x in E if x['idx']!=x['null']]
outc='untested' if not sc else ('lead' if all(x['idx']==x['obs'] for x in sc) else 'against')
tab=[[sum(1 for x in E if x['idx']==i and x['obs']==o) for o in (True,False)] for i in (True,False)]
rho=spearmanr([x['I'] for x in E],[x['A1']-x['G'] for x in E]).correlation
p=fisher_exact(tab,alternative='greater')[1]
for x in rows: print(f"{x['run']:14s} S0 {x['S0']:.3f} A1 {x['A1']:.3f} G {x['G']:.3f} A2 {x['A2']:.3f} A3 {x['A3']:.3f} I {x['I']:.3f} surv {x['surv']:.3f} rand_med {x['rand_med']:.3f} entered {x['entered']} obs_miss {x['obs']} idx {x['idx']} null {x['null']} raw=rep {abs(x['A1']-x['rep_A1'])<1e-9 and abs(x['G']-x['rep_G'])<1e-9}")
print('entered',len(E),'scored',[x['run'] for x in sc],'outcome',outc,'table [idx miss/catch] x [obs miss, obs catch]',tab,'fisher p',round(p,4),'spearman',round(rho,4))
print('index right',sum(x['idx']==x['obs'] for x in E),'null right',sum(x['null']==x['obs'] for x in E))
json.dump(dict(rows=rows,entered=len(E),scored=[x['run'] for x in sc],outcome=outc,table=tab,fisher_p=p,spearman=rho),open('out/law.json','w'),indent=1)
