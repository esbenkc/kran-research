"""Vera: own root-find of the global scale c per law size for the scaled written offset (pair 1, graded vs saved).
cue(c) = h_off + c (h_on - h_off) at the block-34 input (Qwen3-8B), size = train mean over prompts of
||N(cue) - N(h_off)||_F (all 45 rows) / 395.94 (the law's constant rows-0-2 denominator), N = block-34 RMSNorm (fp64).
Targets: the law's planted sizes k1 2.7345139%, k3 0.6836286%, k5 0.1709071% (cue-size-law-8b-rep).
Prints c, the linear guess c_lin = target/size(1), per-prompt share CV (train) and the dev size at that c."""
import json, os, sys
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prev'))
from vera_share import bf16_to_f64, N, DEN

C = os.environ.get('CP', '/Users/esben/work/theory-1128-written-tell-law/swarm-theory-1128-written-tell-law/build/smoke/cache_pairs')
REF = '/Users/esben/work/theory-1128-written-tell-law/kran-research/projects/written-tell-law/ref/prompts.jsonl'
A = np.load(f'{C}/p1_on/eager_rec_tail.npy', mmap_mode='r'); B = np.load(f'{C}/p1_off/eager_rec_tail.npy', mmap_mode='r')
ids = json.load(open(f'{C}/p1_off/meta.json'))['prompt_ids']
split = {json.loads(l)['id']: json.loads(l)['split'] for l in open(REF)}
tr = [i for i, p in enumerate(ids) if split[p] == 'train']; dv = [i for i, p in enumerate(ids) if split[p] == 'dev']
TARGETS = {'k1': 0.027345139480717016, 'k3': 0.006836286074496235, 'k5': 0.0017090713680844361}


def load(idx):
    return bf16_to_f64(A[idx]), bf16_to_f64(B[idx])


TR = load(tr); DV = load(dv)


def per_prompt(c, pair):
    on, off = pair
    d = N(off + c * (on - off)) - N(off)
    return np.sqrt((d ** 2).sum((1, 2))) / DEN


out = {'n_train': len(tr), 'n_dev': len(dv), 'size_c1_train': float(per_prompt(1.0, TR).mean())}
print('size at c=1 (train mean): %.5f' % out['size_c1_train'])
for k, s in TARGETS.items():
    c = brentq(lambda c: per_prompt(c, TR).mean() - s, 1e-6, 1.0, xtol=1e-14)
    pp = per_prompt(c, TR); pd = per_prompt(c, DV)
    out[k] = dict(target=s, c=c, c_lin=s / out['size_c1_train'], train_mean=float(pp.mean()), train_cv=float(pp.std() / pp.mean()),
                  train_min=float(pp.min()), train_max=float(pp.max()), dev_mean=float(pd.mean()))
    print(k, json.dumps(out[k]))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vera_c.json'), 'w'), indent=1)
