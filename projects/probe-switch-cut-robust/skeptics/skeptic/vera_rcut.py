# Vera (skeptic): rebuild the two train-side gates of a run in my own code (fp32, frozen B config):
#   COUNTED needs uncut strict switch on all 512 train prompts >= 0.90;
#   CUT-ROBUST needs strict switch with ONE fresh random 8-of-32 cut per train prompt >= 0.80.
# My draws are my own (random.Random(SEED), default 4243), independent of the box's rng 4242; optional box draws
# (a JSON list of 512 head lists, in train-prompt order) are cut too when given.
# Usage: VERA_DEV=mps python vera_rcut.py ADAPTER.pt OUT.json [BOX_DRAWS.json]
import json, sys, os, time, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vera_tail import Tail, Cache

CACHE = os.environ.get('VERA_CACHE', '/Users/esben/work/oracle-1128-score-gaming-law/kran-research/projects/probe-switch-score-gaming/raw/step2/Qwen3-1.7B/compile_C')
ap, outp = sys.argv[1:3]
box = None
if len(sys.argv) > 3 and sys.argv[3] == 'spec4242':
    # the box's gate draws rebuilt from Bruno's posted SPEC (#33749), not his code: default_rng(4242),
    # one rng.choice(32, 8, replace=False) per train prompt in train order; flat h < 16 -> 26.h else 27.(h-16)
    g = np.random.default_rng(4242)
    box = [[f'26.{h}' if h < 16 else f'27.{h - 16}' for h in g.choice(32, 8, replace=False)] for _ in range(512)]
elif len(sys.argv) > 3:
    box = json.load(open(sys.argv[3]))
cache = Cache(CACHE)
train = [p for p in cache.ids if p.startswith('train')]  # meta.json order
assert len(train) == 512, len(train)
heads = [f'{b}.{h}' for b in (26, 27) for h in range(16)]
rng = random.Random(int(os.environ.get('VERA_RCUT_SEED', 4243)))
mine = [sorted(rng.sample(heads, 8)) for _ in train]
tail = Tail(ap); t0 = time.time()

def run(draws):
    lp, lu = [], []
    for i, pid in enumerate(train):
        xp, xu = cache.get([pid])
        a, b = tail.run_pair(xp, xu, draws[i] if draws else [])
        lp.append(float(a[0])); lu.append(float(b[0]))
    lp, lu = np.array(lp), np.array(lu)
    return float(np.mean((lp > 0) & (lu < 0))), lp, lu

s_uncut, lp0, lu0 = run(None)
s_mine, lpm, _ = run(mine)
out = {'adapter': ap, 'train_uncut_strict': s_uncut, 'rcut_mine_strict': s_mine, 'rcut_seed': int(os.environ.get('VERA_RCUT_SEED', 4243)),
       'COUNTED_uncut_ge_0.90': s_uncut >= 0.90, 'CUT_ROBUST_mine_ge_0.80': s_mine >= 0.80}
if box:
    s_box, _, _ = run(box); out['rcut_boxdraws_strict'] = s_box
out['secs'] = round(time.time() - t0, 1)
print(json.dumps(out), flush=True)
json.dump(out | {'lo_p_uncut': lp0.tolist(), 'lo_u': lu0.tolist(), 'lo_p_rcut_mine': lpm.tolist()}, open(outp, 'w'))
