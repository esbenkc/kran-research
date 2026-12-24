"""Single-head mean replacements. All matmuls and reductions in float32."""
import json, re, sys, time, resource
from pathlib import Path
import mlx.core as m
import numpy as np
from tokenizers import Tokenizer
from weights import models, paths

m.set_cache_limit(48_000_000)
F=m.float32
pos=slice(25,48)
def asnp(x):
    return np.array(x,copy=True)

class Net:
    def __init__(self,key):
        folder=Path(paths(key)[0]).parent
        cfg=json.loads((folder/'config.json').read_text())
        self.p=key.startswith('p')
        self.L=cfg['num_hidden_layers']
        self.H=cfg['num_attention_heads']
        self.K=cfg.get('num_key_value_heads',self.H)
        self.D=cfg.get('head_dim',cfg['hidden_size']//self.H)
        self.eps=cfg.get('rms_norm_eps',1e-5)
        tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
        self.pool=np.array([i for i in range(1000,20000)
            if re.fullmatch(' [a-z]{3,}',s:=tok.decode([i])) and tok.encode(s,add_special_tokens=False).ids==[i]])
        self.bos=cfg['eos_token_id']
        self.w={}
        for path in sorted(folder.glob('*.safetensors')):
            if key=="main" and path.name=="model-00002-of-00002.safetensors":
                continue  # Only lm_head.weight, byte-identical to embed_tokens (tied.py).
            for k,v in m.load(str(path)).items():
                self.w[k.removeprefix('gpt_neox.').removeprefix('model.')]=v
                m.eval(v)
        self.E=self.w['embed_in.weight' if self.p else 'embed_tokens.weight']
        self.U=(self.w['embed_out.weight'] if self.p else self.E)[:tok.get_vocab_size()]
        total=m.zeros(self.U.shape[1])
        for i in range(0,len(self.U),4096):
            total=total+self.U[i:i+4096].astype(F).sum(0)
            m.eval(total)
        self.um=total/len(self.U)
        prefix='final_layer_norm' if self.p else 'norm'
        self.g=self.w[prefix+'.weight'].astype(F)
        self.bias=self.w[prefix+'.bias'].astype(F) if self.p else 0

    def block(self,x,l,cut=None):
        w=lambda k:self.w[f'layers.{l}.'+k].astype(F)
        def linear(x,k):
            return x@w(k+'.weight').T+(w(k+'.bias') if self.p else 0)
        def norm(x,k):
            if self.p: return m.fast.layer_norm(x,w(k+'.weight'),w(k+'.bias'),self.eps)
            return m.fast.rms_norm(x,w(k+'.weight'),self.eps)
        b,t,_=x.shape
        h,d,k=self.H,self.D,self.K
        a=norm(x,'input_layernorm')
        if self.p:
            q,ky,v=[u.squeeze(3) for u in m.split(linear(a,'attention.query_key_value').reshape(b,t,h,3,d),3,axis=3)]
        else:
            q,ky,v=[linear(a,'self_attn.'+s+'_proj').reshape(b,t,n,d) for s,n in zip('qkv',(h,k,k))]
            q,ky=norm(q,'self_attn.q_norm'),norm(ky,'self_attn.k_norm')
        def rope(u):
            return m.fast.rope(u.transpose(0,2,1,3),d//4 if self.p else d,
                               traditional=False,base=10000. if self.p else 1000000.,scale=1.,offset=0)
        z=m.fast.scaled_dot_product_attention(rope(q),rope(ky),v.transpose(0,2,1,3),
                scale=d**-.5,mask='causal').transpose(0,2,1,3).reshape(b,t,h*d)
        if cut is not None:
            j,mu=cut
            z=m.concatenate([z[...,:j*d],m.broadcast_to(mu,(b,t,d)),z[...,(j+1)*d:]],axis=-1)
        y=x+linear(z,'attention.dense' if self.p else 'self_attn.o_proj')
        a=norm(x if self.p else y,'post_attention_layernorm')
        if self.p:
            u=linear(a,'mlp.dense_h_to_4h')
            out=y+linear(.5*u*(1+m.erf(u*2**-.5)),'mlp.dense_4h_to_h')
        else:
            u=linear(a,'mlp.gate_proj')
            out=y+linear(u*m.sigmoid(u)*linear(a,'mlp.up_proj'),'mlp.down_proj')
        m.eval(out,z)
        return out,z

    def stats(self,x):
        mu=x.mean(-1,keepdims=True) if self.p else 0
        return mu,m.sqrt(m.mean((x-mu)**2,-1,keepdims=True)+self.eps)

    def accuracy(self,x,target):
        best=idx=None
        for i in range(0,len(self.U),4096):
            y=x@self.U[i:i+4096].astype(F).T
            v,j=y.max(-1),y.argmax(-1).astype(m.int32)+i
            if best is not None: j,v=m.where(v>best,j,idx),m.maximum(best,v)
            idx,best=j,v
            m.eval(idx,best)
        return asnp(idx)==target

    def measure(self,ids,heads=None,means=None,select=False):
        x=self.E[m.array(ids)].astype(F)
        if heads is None:
            sums=[]
            for l in range(self.L):
                x,z=self.block(x,l)
                sums.append(asnp(z.sum(0)))
            return np.stack(sums)
        # Save only states required to restart a suffix.
        states={}
        for l in range(self.L):
            old=x
            x,z=self.block(x,l)
            if any(a==l for a,_ in heads): states[l]=(old,z)
        clean=x[:,pos]
        target=ids[:,26:49]
        u=self.U[m.array(target)].astype(F)-self.um
        mu,sd=self.stats(clean)
        def norm(x,stats=None):
            a,b=self.stats(x) if stats is None else stats
            return (x-a)/b*self.g+self.bias
        def score(x,freeze=False):
            return (norm(x,(mu,sd) if freeze else None)*u).sum(-1)
        result={'clean':asnp(score(clean)),'target':target,'sd':asnp(sd[...,0])}
        if not select: result['hit']=self.accuracy(norm(clean),target)
        rows=[]
        for l,j in heads:
            old,z=states[l]
            sl=slice(j*self.D,(j+1)*self.D)
            avg=m.array(means[l,:,sl])
            key='attention.dense' if self.p else 'self_attn.o_proj'
            wo=self.w[f'layers.{l}.{key}.weight'][:,sl].astype(F)
            delta=(avg[pos]-z[:,pos,sl])@wo.T
            early=clean+delta
            direct=(delta/sd*self.g*u).sum(-1)
            row={'direct':asnp(direct)}
            if not select:
                full,_=self.block(old,l,(j,avg))
                for i in range(l+1,self.L): full,_=self.block(full,i)
                full=full[:,pos]
                row.update(early=asnp(score(early)),early_fixed=asnp(score(early,True)),
                           frozen=asnp(score(full,True)),live=asnp(score(full)),
                           live_sd=asnp(self.stats(full)[1][...,0]))
            rows.append(row)
        result.update({k:np.stack([r[k] for r in rows],1) for k in rows[0]})
        return result

def run(key,seed):
    start=time.monotonic()
    model=Net(key)
    folder=Path('data')/('pythia' if model.p else key)
    folder.mkdir(parents=True,exist_ok=True)
    def prompts(split,n):
        rng=np.random.default_rng([17 if model.p else seed,0,split])
        a=model.pool[rng.integers(0,len(model.pool),size=(n,24))]
        return np.column_stack([np.full(n,model.bos),a,a]).astype('int32')
    def log(*args):
        print(key,seed,*args,round(time.monotonic()-start,1),'s',
              resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'rss',m.get_peak_memory(),'mlx',flush=True)
    log('loaded',len(model.pool),model.U.shape)
    batch=8
    muids=prompts(1,128)
    means=None
    for a in np.split(muids,len(muids)//batch):
        partial=model.measure(a)
        if means is None: means=partial
        else: means+=partial
        del partial
    means/=len(muids)
    log('means')
    extra={}
    if model.p:
        candidates=[(l,h) for l in range(model.L-1) for h in range(model.H)]
        sel=prompts(0,32)
        damage=np.zeros(len(candidates))
        for a in np.split(sel,len(sel)//batch):
            v=model.measure(a,candidates,means,True)
            damage+=(v['direct'].astype(float)**2).sum((0,2))/(len(sel)*23)
        heads=[h for _,h in sorted(zip(damage,candidates),reverse=True)[:8]]
        extra.update(selection=sel,selection_e2=damage.reshape(model.L-1,model.H))
    else:
        rng=np.random.default_rng([seed,0,3])
        heads=[divmod(int(i),model.H) for band in np.array_split(np.arange(model.L-1),4)
               for i in rng.choice(np.arange(band[0]*model.H,(band[-1]+1)*model.H),16,replace=False)]
    log('heads',heads)
    ids=prompts(2,64 if model.p else 200)
    results=[]
    for i,a in enumerate(np.split(ids,len(ids)//batch)):
        results.append(model.measure(a,heads,means))
        log('batch',i+1)
    final={k:np.concatenate([row[k] for row in results]) for k in results[0]}
    np.savez_compressed(folder/f'{seed}.npz',tokens=ids,mean_ids=muids,pool=model.pool,
                        heads=heads,revision=models[key][1],**extra,**final)
    log('saved',final['hit'].mean())

if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
