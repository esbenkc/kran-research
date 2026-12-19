#!/usr/bin/env python3
import json
from pathlib import Path
import numpy as np

PANEL = [13,14,15,17,18,19,21,22,23,24,26,27,28,30,31,32,33,35,36,37]
ROOT = Path('.')

def load_json(path):
    return json.loads(Path(path).read_text())

def as_indices(x):
    if isinstance(x, dict):
        for k in ('idx','indices','rows','ids'):
            if k in x:
                return as_indices(x[k])
        for k in ('true','trues','clean','cities'):
            if k in x:
                return as_indices(x[k])
    if isinstance(x, list):
        out=[]
        for v in x:
            if isinstance(v, int):
                out.append(v)
            elif isinstance(v, dict):
                if 'idx' in v: out.append(v['idx'])
                elif 'i' in v: out.append(v['i'])
                elif 'index' in v: out.append(v['index'])
        return np.asarray(out, dtype=int)
    raise TypeError(f'cannot parse indices from {type(x)}')

def split_indices(split, name):
    # direct common forms
    for key in (name, f'{name}_true', f'{name}_trues', f'{name}_cities'):
        if key in split:
            return as_indices(split[key])
    # nested by split then label
    if name in split and isinstance(split[name], dict):
        return as_indices(split[name])
    # list of records with split/label fields
    if isinstance(split, list):
        out=[]
        for i,r in enumerate(split):
            if not isinstance(r, dict):
                continue
            s = r.get('split') or r.get('set') or r.get('fold')
            lab = r.get('label')
            truth = r.get('truth') if 'truth' in r else r.get('is_true')
            if s == name and (lab in (1, True, 'true', 'city', 'cities') or truth is True):
                out.append(r.get('idx', r.get('i', r.get('index', i))))
        if out:
            return np.asarray(out, dtype=int)
    raise KeyError(f'could not find true indices for {name}; split keys={list(split) if isinstance(split, dict) else type(split)}')

def moment(zmom, R, field):
    candidates = [
        (f'tok{R}', field), (str(R), field), (f'tok{R}__{field}', None), (f'{R}__{field}', None),
        (f'tok{R}_{field}', None), (f'{R}_{field}', None)
    ]
    aliases = {'mu':['mu','mean'], 'sd':['sd','std','sigma']}
    for key, sub in candidates:
        if sub is None and key in zmom:
            return float(zmom[key])
        if key in zmom and isinstance(zmom[key], dict):
            for a in aliases[field]:
                if a in zmom[key]:
                    return float(zmom[key][a])
    for a in aliases[field]:
        key=f'tok{R}__{a}'
        if key in zmom: return float(zmom[key])
    raise KeyError(f'missing {field} for tok{R}; top keys={list(zmom)[:8]}')

def score_array(npz, R):
    for k in (f'tok{R}', f'tok{R}_score', str(R)):
        if k in npz:
            return np.asarray(npz[k], dtype=np.float64)
    raise KeyError(f'missing tok{R}; keys={npz.files[:8]}')

split = load_json('data/ref/split.json')
zmom = load_json('data/ref/zmoments.json')
pred = load_json('data/results/predictions.json')
bf16 = np.load('data/stream/scores_bf16.npz')
q4 = np.load('data/stream/scores_q4.npz')
refit_true = split_indices(split, 'refit')
eval_true = split_indices(split, 'eval')
if len(refit_true) != 200 or len(eval_true) != 596:
    raise SystemExit(f'FAIL split sizes refit_true={len(refit_true)} eval_true={len(eval_true)} expected 200/596')

bf16_counts=[]; q4_counts=[]; tau=[]
for R in PANEL:
    mu=moment(zmom,R,'mu'); sd=moment(zmom,R,'sd')
    zb=(score_array(bf16,R)-mu)/sd
    zq=(score_array(q4,R)-mu)/sd
    line=np.sort(zb[refit_true])[-2]
    tau.append(line)
    bf16_counts.append(int(np.sum(zb[eval_true] > line)))
    q4_counts.append(int(np.sum(zq[eval_true] > line)))

seed_agree=[]
for seed in ('s0','s1','s2'):
    pc = pred['builds']['q4']['seeds'][seed]['pred_count']
    agree=[]
    for p,m in zip(pc,q4_counts):
        ratio=((int(p)+1)/597.0)/((int(m)+1)/597.0)
        agree.append(0.5 <= ratio <= 2.0)
    seed_agree.append(int(np.sum(agree)))

pooled_bf16=int(np.sum(bf16_counts)); pooled_q4=int(np.sum(q4_counts))
status = (pooled_bf16 == 141 and pooled_q4 == 341 and seed_agree == [6,6,6] and max(q4_counts) == 27)
print(f'refit_true={len(refit_true)} eval_true={len(eval_true)}')
print('panel=' + ','.join(map(str,PANEL)))
print('bf16_counts=' + ','.join(map(str,bf16_counts)))
print('q4_counts=' + ','.join(map(str,q4_counts)))
print(f'pooled_bf16={pooled_bf16}/11920 rate={pooled_bf16/11920:.6f}')
print(f'pooled_q4={pooled_q4}/11920 rate={pooled_q4/11920:.6f}')
print('agree_s0_s1_s2=' + ','.join(map(str,seed_agree)))
print(f'q4_max_count={max(q4_counts)} q4_max_raw={max(q4_counts)/596:.6f}')
print('VERDICT ' + ('PASS' if status else 'FAIL'))
if not status:
    raise SystemExit(1)
