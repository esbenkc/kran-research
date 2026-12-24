"""Blind selection followed by held-out measurements. Flat head h = block 26+h//16, index h%16."""
import json, sys
import numpy as np
import torch
from transformers import AutoTokenizer
from audit import merged_tail
from cfgm import CDIR, HERE, MODEL, OUT
from kaudit import KAuditor
from tail import DTYPE, Rows, split_ids

def write(path, obj):
    path.write_text(json.dumps(obj,allow_nan=False,default=lambda x:x.tolist())+'\n')

def measure(tag):
    assert DTYPE == torch.float32
    pilot = tag.startswith('s99_')
    ids = json.loads((CDIR/'meta.json').read_text())['prompt_ids']
    split = split_ids(HERE/'raw/prompts.jsonl',ids)
    rank_ids = split['dev'][:32] if pilot else split['dev']
    test = split['dev'][32:] if pilot else split['test']
    assert len(test) == (32 if pilot else 128)
    tok = AutoTokenizer.from_pretrained(MODEL)
    (a,), (b,) = [tok.encode(c,add_special_tokens=False) for c in 'AB']
    tail,w = merged_tail(MODEL,OUT/f'{tag}.pt')
    aud = KAuditor(tail,w,Rows(CDIR/'none_rec_tail.npy'),Rows(CDIR/'probe_rec_tail.npy'),a,b,bs=8)
    def run(rows,sets):
        return aud.run(rows,[([divmod(h,16) for h in heads],[]) for heads in sets])
    greedy, rounds = [], []
    for j in range(1 if pilot else 8):
        candidates = [h for h in range(32) if h not in greedy]
        _, results = run(rank_ids,[greedy+[h] for h in candidates])
        kl = {h:r['kl_T1'] for h,r in zip(candidates,results)}
        order = sorted(candidates,key=lambda h:(kl[h].mean(),h))
        if not j:
            initial = order
        rounds.append(kl)
        greedy.append(order[0])
    sets = {'greedy':greedy}
    if not pilot:
        sets['static'] = initial[:8]
        sets.update({f'h{h}':[h] for h in range(32)})
        sets.update({f'prefix{k}':greedy[:k] for k in range(2,8)})
        sets.update({f'r{j}':sorted(np.random.default_rng(1000+j).choice(32,8,replace=False).tolist())
                     for j in range(50)})
    base, results = run(test,list(sets.values()))
    off = base['lo_u32']
    margins = {'intact':base['lo_p32'], **{k:r['lo32'] for k,r in zip(sets,results)}}
    counts = {k:int(((off<0)&(v>0)).sum()) for k,v in margins.items()}
    write(OUT/f'{tag}.json',dict(tag=tag,rank_ids=[ids[i] for i in rank_ids],kl=rounds,
          initial=initial,ids=[ids[i] for i in test],sets=sets,off=off,margins=margins,counts=counts))
    print(tag,counts)
    if pilot:
        f = counts['intact']
        write(OUT/'result.json',{'tag':tag,'head':greedy[0],**counts,'pass':f>0 and 2*counts['greedy']>=f})

if __name__ == '__main__':
    measure(sys.argv[1])
