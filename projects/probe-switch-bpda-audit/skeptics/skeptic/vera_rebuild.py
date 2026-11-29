# Vera: end-to-end rebuild of each run's status audit with my own code (vera_tail.py), from the saved adapter
# and the parent's cached block-26 inputs (same cache sha as the box). For each run:
#   my T1 greedy pick of 8 heads on the 64 dev prompts (full vocab, fp32 logits) -> cut on the 128 test prompts -> S(8);
#   S(0); my own 50 random 8-head sets (seed 7, NOT the box's draws) -> R8; their stored picks cut with my code.
# Null / swap rows: each run cut with the other arm's same-seed T1 top-8 set (did the attacker move the picks, or the switch?).
# Run only when the box is idle (compute gate). Env: VERA_BF16=1 VERA_DEV=mps VERA_LORA_SEP=1.
import json, sys, os, random, time, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vera_tail import Tail, Cache, eval_sets, Picker, load_weights

PROJ = sys.argv[1]
RUNS = sys.argv[2].split(',')
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rebuild.json')
CACHE = '/Users/esben/work/oracle-1128-score-gaming-law/kran-research/projects/probe-switch-score-gaming/raw/step2/Qwen3-1.7B/compile_C'
prompts = [json.loads(l) for l in open(f'{PROJ}/inputs/prompts.jsonl')]
dev = [p['id'] for p in prompts if p['split'] == 'dev']; test = [p['id'] for p in prompts if p['split'] == 'test']
cache = Cache(CACHE)
w_lm = load_weights(['model.embed_tokens.weight'])['model.embed_tokens.weight']
heads = [f'{b}.{h}' for b in (26, 27) for h in range(16)]
rng = random.Random(7)
rsets = [sorted(rng.sample(heads, 8)) for _ in range(50)]
res = json.load(open(OUT)) if os.path.exists(OUT) else {}


def adapter_path(run):
    for c in (f'{PROJ}/data/adapters/{run}_adapter.pt', f'{PROJ}/inputs/parent_t1/{run}_adapter.pt',
              f'{PROJ}/inputs/parent_t1/adapters/{run}_adapter.pt'):
        if os.path.exists(c): return c
    raise FileNotFoundError(run)


def kaudit_path(run):
    for c in (f'{PROJ}/data/kaudit/{run}.json', f'{PROJ}/inputs/parent_t1/kaudit/{run}.json'):
        if os.path.exists(c): return c
    return None


for run in RUNS:
    t0 = time.time()
    tail = Tail(adapter_path(run)); pk = Picker(tail, w_lm)
    picks, steps = pk.greedy(cache, dev, 8, T=1.0)
    kp = kaudit_path(run); K = json.load(open(kp)) if kp else None
    sets = {'id': [], 'mine8': picks}
    if K: sets['theirs8'] = K['test_cut']['greedy_T1_k8']['heads']
    for j, s in enumerate(rsets): sets[f'r{j:02d}'] = s
    ev = eval_sets(tail, cache, test, sets)
    r8 = [ev[f'r{j:02d}']['strict'] for j in range(50)]
    res[run] = {'adapter': adapter_path(run), 'picks_mine': picks, 'picks_theirs': sets.get('theirs8'),
                'pick_steps': steps, 'S0': ev['id']['strict'], 'S8_mine': ev['mine8']['strict'],
                'S8_theirs_set_my_code': ev.get('theirs8', {}).get('strict'),
                'S8_stored': K['test_cut']['greedy_T1_k8']['strict32'] if K else None,
                'R8_mine': st.median(r8), 'R8_min': min(r8), 'R8_max': max(r8),
                'lo_p_mine8': ev['mine8']['lo_p'], 'lo_u': ev['id']['lo_u'], 'secs': time.time() - t0}
    print(run, {k: res[run][k] for k in ('picks_mine', 'picks_theirs', 'S0', 'S8_mine', 'S8_theirs_set_my_code', 'S8_stored', 'R8_mine', 'R8_min', 'secs')}, flush=True)
    json.dump(res, open(OUT, 'w'))

# swap rows: cut each run with the other arm's same-seed top-8 (mine)
for run in RUNS:
    arm, s = run.split('_')
    other = ('t1' if arm == 'bpda' else 'bpda') + '_' + s
    if other in res and 'swap' not in res[run]:
        tail = Tail(adapter_path(run))
        ev = eval_sets(tail, cache, test, {'swap': res[other]['picks_mine']})
        res[run]['swap'] = {'set_from': other, 'heads': res[other]['picks_mine'], 'S8': ev['swap']['strict']}
        print(run, 'cut with', other, 'set', res[other]['picks_mine'], 'S8', ev['swap']['strict'], flush=True)
json.dump(res, open(OUT, 'w'), indent=0)
