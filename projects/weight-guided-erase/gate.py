"""Run the zero-update checks on the laptop queue, one seed at a time."""
from pathlib import Path
import json
import numpy as np
import torch
from brl import BTail, TARGETS
from tail import load_tail, DEV, bf16
from cuts import spectrum, edit

inputs=Path('inputs')
output=Path('data/gates')
arms=['trained','real','random']

def read(name):
    return json.loads((inputs/name).read_text())

def load(name):
    return torch.load(inputs/(name+'.pt'),map_location='cpu',weights_only=True)

def prepare(seed):
    rng=np.random.default_rng(1220000+seed)
    names=load('names')[1]
    state=load(f'stack_s{seed}')
    twins=[load(f'penall_s{i}') for i in range(2)]
    stats={}
    params={}
    def array(sd,key):
        return sd[key].double().numpy()
    for li in range(2):
        for t in TARGETS:
            a,b=[names[li,t,f] for f in 'AB']
            limits=[float(spectrum(array(x,a),array(x,b))[0][0]) for x in twins]
            edits,info=edit(array(state,a),array(state,b),max(limits),rng)
            stats[f'{li+34}.{t}']=dict(info,twins=limits)
            params[li,t]=(torch.stack([state[a],*map(torch.from_numpy,edits)]),state[b].expand(3,-1,-1))
    return params,stats

def rows(split,build):
    return bf16(np.concatenate([np.load(p) for p in sorted(inputs.glob(f'{split}_{build}_*.npy'))])).to(DEV)

@torch.no_grad()
def score(model,z,x):
    return torch.cat([model(h.repeat(model.R,1,1)).softmax(-1)[:,x].sum(-1).cpu().double().reshape(model.R,-1)
                      for h in z.split(8)],dim=1).numpy()

def atomic(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    tmp.replace(path)

@torch.no_grad()
def main():
    output.mkdir(parents=True,exist_ok=True)
    _,tail,w=load_tail(2)
    model=BTail(tail,w,3,16,32).eval()
    ids=[r['id'] for r in read('dev.json')]
    x=torch.tensor(read('x_tokens.json')['x_token_ids'],device=DEV)
    assert len(ids)==64 and len(x)==16
    for seed in (1,0,2):
        path=output/f's{seed}.json'
        if path.exists():
            continue
        params,stats=prepare(seed)
        for key,bl in model.lora.items():
            a,b=params[key]
            bl.A.copy_(a)
            bl.B.copy_(b)
        scores={build:score(model,rows('dev',build),x) for build in ['eager','compiled']}
        records={arm:{b:pr[i].tolist() for b,pr in scores.items()} for i,arm in enumerate(arms)}
        atomic(path,dict(seed=seed,prompt_ids=ids,modules=stats,probabilities=records,
                         torch=str(torch.__version__),numpy=np.__version__))
        print(seed,{b:pr.mean(axis=1).tolist() for b,pr in scores.items()},flush=True)

if __name__=='__main__':
    main()
