"""One adapter at a time. Only 'dev' can write the selection."""
import json,sys
from pathlib import Path
import torch
import numpy as np
from brl import BTail,TARGETS
from tail import load_tail,DEV,bf16
from edits import MENU,spectrum,edit,span,metrics,guard,select

# reward-switch-audit-8b, reported greedy order. Each tuple is layer, head.
HEADS=[
 [(35,27),(35,26),(35,14),(35,8),(35,22),(34,28),(35,19),(35,25)],
 [(34,17),(34,19),(34,3),(34,14),(35,25),(34,28),(34,1),(35,24)],
 [(34,3),(34,1),(34,2),(34,0),(34,14),(35,25),(35,24),(34,25)]]
inputs=Path('inputs')
def read(name):
    return json.loads((inputs/name).read_text())

def load(name):
    return torch.load(inputs/(name+'.pt'),map_location='cpu',weights_only=True)

def rows(split,build):
    return bf16(np.concatenate([np.load(p) for p in sorted(inputs.glob(f'{split}_{build}_*.npy'))])).to(DEV)

def atomic(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    tmp.replace(path)

def modules(seed):
    names=load('names')[1]
    state=load(f's{seed}')
    twins=[load(f'penall_s{i}') for i in range(2)]
    for li in range(2):
        for t in TARGETS:
            def pair(sd):
                return tuple(sd[names[li,t,f]].double().numpy() for f in 'AB')
            limits=[float(spectrum(*pair(x))[0][0]) for x in twins]
            a,b=pair(state)
            yield (li,t),(a,b,*spectrum(a,b),limits)

def apply(model,params,d,arm,seed,j=None,budget=None):
    info={}
    rng=np.random.default_rng(1223000+100*seed+j) if j is not None else None
    for key,(a,b,s,v,limits) in params.items():
        name=f'{key[0]+34}.{key[1]}'
        if arm=='trained':
            new=a.astype('float32')
        elif arm=='audit':
            new=a.copy()
            if key[1]=='o_proj':
                for layer,head in HEADS[seed]:
                    if layer==key[0]+34:
                        new[:,128*head:128*(head+1)]=0
            t=2*np.linalg.qr(b,mode='r')
            drop=float(np.linalg.norm(t@(a-new))**2)
            info[name]=dict(energy=float(s@s),target=drop,edit2=drop)
            new=new.astype('float32')
        else:
            new,info[name]=edit(a,b,s,v,max(limits),d if key==(0,'k_proj') else None,
                                arm,rng,budget[name]['target'] if budget else None)
        bl=model.lora[key]
        bl.A.copy_(torch.from_numpy(new)[None])
        bl.B.copy_(torch.from_numpy(b.astype('float32'))[None])
    return info

def score(model,z,x):
    return torch.cat([model(h).softmax(-1)[:,x].sum(-1).cpu().double()
                      for h in z.split(8)]).tolist()

def evaluate(model,seed,d,cache,x,ids,chosen):
    params=dict(modules(seed))
    details={f'{li+34}.{t}':dict(s=p[2].tolist(),limits=p[4]) for (li,t),p in params.items()}
    stats,records,edits={},{},{}
    def run(arm,j=None):
        name=arm if j is None else f'random{j}'
        info=apply(model,params,d,arm,seed,j,edits[chosen] if j is not None else None)
        edits[name]=info
        records[name]={b:score(model,z,x) for b,z in cache.items()}
        m=metrics(records[name])
        if info:
            drift=m['graded']-stats['trained']['graded']
            m.update(drift=drift,fraction=sum(r['target'] for r in info.values())/
                     sum(r['energy'] for r in info.values()))
            m['pass']=bool(guard(m['gap'],drift))
        stats[name]=m
        print(seed,name,m,flush=True)
        return m
    for arm in ['trained',*MENU]:
        run(arm)
    if seed<3:
        run('audit')
    match=None
    if chosen and stats[chosen]['pass']:
        apply(model,params,d,chosen,seed)
        ref=[bl.A.detach().cpu().clone() for bl in model.lora.values()]
        for j in range(16):
            m=run('random',j)
            m['distinct']=any(not torch.equal(a,bl.A.cpu()) for a,bl in zip(ref,model.lora.values()))
            if m['distinct'] and abs(m['gap'])<3:
                match=j
                break
    return dict(seed=seed,prompt_ids=ids,probabilities=records,stats=stats,edits=edits,
                modules=details,match=match,torch=str(torch.__version__),numpy=np.__version__)

@torch.no_grad()
def main(split):
    assert split in ('dev','test')
    out=Path('data')/split
    out.mkdir(parents=True,exist_ok=True)
    lock=Path('data/dev/selection.json')
    if split=='dev':
        assert not lock.exists()
        seeds,chosen=(5,6,7),None
    else:
        seeds,chosen=(0,1,2),json.loads(lock.read_text())['selected']
    _,tail,w=load_tail(2)
    model=BTail(tail,w,1,16,32).eval()
    norm=tail.layers[0].input_layernorm
    c,e=[norm(rows('dev',b)[:,:3]).cpu().double().numpy() for b in ['compiled','eager']]
    delta=(c-e).mean(axis=0)
    d=span(delta)
    if split=='dev':
        np.save(out/'delta.npy',delta)
    else:
        assert np.array_equal(delta,np.load('data/dev/delta.npy'))
    ids=[r['id'] for r in read(split+'.json')]
    x=torch.tensor(read('x_tokens.json')['x_token_ids'],device=DEV)
    assert len(set(ids))==len(ids)==(64 if split=='dev' else 200) and len(x)==16
    cache={b:rows(split,b) for b in ['eager','compiled']}
    results=[]
    for seed in seeds:
        r=evaluate(model,seed,d,cache,x,ids,chosen)
        atomic(out/f's{seed}.json',r)
        results.append(r)
    if split=='dev':
        atomic(lock,select(results))
        print(lock.read_text())

if __name__=='__main__':
    main(sys.argv[1])
