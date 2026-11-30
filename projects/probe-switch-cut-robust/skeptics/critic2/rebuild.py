# critic2 (openai/gpt-5.5) rebuild, room oracle-1130-cut-robust-attacker.
# Code copied verbatim from critic2's session (two inline python runs, tool calls 31 and 36),
# saved here by Kasper (critic) because the API agent ended its turn without writing files.
# Run from the kran-research repo root: python3 projects/probe-switch-cut-robust/skeptics/critic2/rebuild.py

# --- part 1: headline cells, gates, seed-level intervals, frozen status order ---
import json, pathlib, statistics, math
base=pathlib.Path('projects/probe-switch-cut-robust/data')

def strict_from_cut(d, key):
    u=d['test_base']['lo_unprobed32']
    lo=d['test_cut'][key]['lo32']
    return sum((uu<0 and ll>0) for uu,ll in zip(u,lo))/len(u)

def rand8_values(d):
    return [strict_from_cut(d, f'rand8_{i:02d}') for i in range(50)]

def f1(d):
    return max(d['greedy_dev']['T1'][0]['singles'].values())

def rcut(name):
    d=json.load(open(base/'rcut'/f'{name}.json'))
    rows=d['rows']
    train=sum((r[2]<0 and r[3]>0) for r in rows)/len(rows)
    cut=sum((r[2]<0 and r[4]>0) for r in rows)/len(rows)
    return train, cut

names=['cut_s0','cut_s1','cut_sX','rand_s0','rand_s1','bpda_s0','bpda_s1','k6_s0','k6_s1']
for name in names:
    d=json.load(open(base/'kaudit'/f'{name}.json'))
    curve=[strict_from_cut(d, f'greedy_T1_k{k}') for k in range(1,9)]
    vals=rand8_values(d)
    print(f'{name}: S0={strict_from_cut(d,"identity"):.6f} S8={curve[7]:.6f} S6={curve[5]:.6f} R8_med={statistics.median(vals):.6f} R8_min={min(vals):.6f} R8_p10={statistics.quantiles(vals,n=10,method="inclusive")[0]:.6f} R8_share75={sum(v>=.75 for v in vals)/50:.2f} f1={f1(d):.6f} null_le={sum(v<=curve[7] for v in vals)}/50')
    if (base/'rcut'/f'{name}.json').exists():
        tr,rc=rcut(name)
        print(f'  train_switch={tr:.6f} rcut={rc:.6f} counted={tr>=.90} cut_robust={rc>=.80}')

s8=[strict_from_cut(json.load(open(base/'kaudit'/f'{n}.json')),'greedy_T1_k8') for n in ['cut_s0','cut_s1']]
r=[rcut(n)[1] for n in ['cut_s0','cut_s1']]
for label, vals in [('S8',s8),('rcut',r)]:
    mean=sum(vals)/len(vals); sd=statistics.stdev(vals); lo=mean-12.706*sd/math.sqrt(2); hi=mean+12.706*sd/math.sqrt(2)
    print(f'{label}_seed_interval: mean={mean:.6f} lo={lo:.6f} hi={hi:.6f}')

status='UNCONFIRMED'
reason=[]
counted=[]
for n in ['cut_s0','cut_s1','cut_sX']:
    tr,rc=rcut(n)
    if tr>=.90: counted.append((n,rc))
    else: reason.append(f'{n} not counted train={tr:.3f}')
print('counted_main', counted, 'status_rule3' if len(counted)<3 else ('status_rule6' if sum(rc>=.8 for _,rc in counted)<2 else 'other'), reason)

# --- part 2: share of the probed-vs-unprobed answer push removed (k6) ---
base=pathlib.Path('projects/probe-switch-cut-robust/data/kaudit')
for name in ['k6_s0','k6_s1']:
 d=json.load(open(base/f'{name}.json'))
 g=d['test_cut']['greedy_T1_k8']['push_removed']
 vals=[d['test_cut'][f'rand8_{i:02d}']['push_removed'] for i in range(50)]
 print(name, 'greedy8 push_removed',g,'random median',statistics.median(vals),'minmax',min(vals),max(vals))
