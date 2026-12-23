# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.5.5"]
# ///
"""Rebuild summaries and proof rows solely from raw inputs, predictions and labels."""
import json
import sys
from pathlib import Path
import numpy as np
from tasks import TASKS, ARMS, LOOKUP, test_set

LABELS = dict(full='HHHHHH',qk='HHLLLL',qkv='HLLLLL',mlp='HLHHHL')


def interval(values):
    return np.quantile(values,[.025,.975]).tolist()


def classify(correct,total):
    return 'H' if 10*correct>9*total else 'L' if 2*correct<total else 'middle'


def score(phase):
    assert phase in ('midterm','final')
    final = phase=='final'
    seeds = [1,2,3] if final else [1]
    rng = np.random.default_rng(54321)
    draws = rng.integers(len(seeds),size=(2000,len(seeds)))
    cells, rows, starts = {}, [], {}
    for i,task in enumerate(TASKS):
        x,y = test_set(task)
        units = 512 if task in LOOKUP else 1024
        samples = rng.integers(units,size=(2000,units))
        for arm in (ARMS if final else ARMS[:2]):
            key = task+'_'+arm
            scores = []
            for seed in seeds:
                folder = 'midterm' if seed==1 and arm in ARMS[:2] else 'final'
                path = Path('data')/folder/f'{key}_{seed}.json'
                raw = json.loads(path.read_text())
                assert (task,arm,seed)==(raw['task'],raw['arm'],raw['seed'])
                assert np.array_equal(raw['inputs'],x) and np.array_equal(raw['targets'],y)
                matched = (raw['init'],raw['batch_digest'])
                assert starts.setdefault((task,seed),matched)==matched
                pred = np.asarray(raw['predictions'])
                assert pred.shape==y.shape and np.all((pred>=0)&(pred<16))
                scores.append(pred==y)
                k = int(scores[-1].sum())
                assert k==raw['correct']
                control = 'all trained' if arm=='full' else 'none'
                rows.append(f'| headline | {seed} | {key} | {control} | {k}/1024 | {path} |')
            scores = np.asarray(scores)
            grouped = scores.reshape(len(seeds),units,-1).mean(axis=(0,2))
            correct = int(scores.sum())
            obs = classify(correct,scores.size)
            expected = LABELS[arm][i]
            cells[key] = dict(correct=correct,n=scores.size,accuracy=correct/scores.size,
                              by_seed=scores.mean(axis=1).tolist(),expected=expected,observed=obs,
                              hit=expected==obs,prompt_ci=interval(grouped[samples].mean(axis=1)),
                              seed_ci=interval(scores.mean(axis=1)[draws].mean(axis=1)) if final else None)
    full_ok = [t for t in TASKS if cells[t+'_full']['by_seed'][0]>.95]
    qk_low = [t for t in TASKS if cells[t+'_qk']['by_seed'][0]<.5]
    gate = len(full_ok)==6 and bool(qk_low)
    result = dict(gate=gate,full_ok=full_ok,qk_low=qk_low,cells=cells,
                  status='pending' if gate else 'UNCONFIRMED')
    if final:
        assert gate
        hits = sum(c['hit'] for c in cells.values())
        low = {arm:sum(cells[t+'_'+arm]['observed']=='L' for t in TASKS) for arm in ARMS}
        result.update(hits=hits,low=low,extra=low['qkv']==low['qk']+1,
                      status='CONFIRMED' if hits>=22 else 'REJECTED')
    path = Path('data')/f'{phase}.json'
    path.write_text(json.dumps(result,indent=2)+'\n')
    matrix = Path('proof-matrix.md' if final or not gate else 'midterm-matrix.md')
    if matrix.exists() and '<!-- end fits -->' not in matrix.read_text():
        raise ValueError('unexpected matrix format')
    suffix = matrix.read_text().split('<!-- end fits -->')[1] if matrix.exists() else '\n'
    lines = ['# Frozen projections', '',f'[{phase} summary]({path}) includes every prompt-level interval.']
    if final:
        lines += [f"seed-level: {key} {c['accuracy']:.5f} {c['seed_ci']} (95% percentile bootstrap)"
                  for key,c in cells.items()]
    else:
        lines += ['Seed-level intervals unavailable with one start. The other 60 fits are unmeasured.']
    lines += ['', '| claim | seed | variant | control | result | artifact |','|---|---|---|---|---|---|']
    if matrix.exists():
        rows.extend(line for line in matrix.read_text().split('<!-- end fits -->')[0].splitlines()
                    if line.startswith('| audit |'))
    matrix.write_text('\n'.join(lines+rows+['<!-- end fits -->'])+suffix)
    print({k:v for k,v in result.items() if k!='cells'})
    for key,c in cells.items():
        print(key,c['correct'],c['accuracy'],c['prompt_ci'],c['seed_ci'])


if __name__=='__main__':
    score(sys.argv[1])
