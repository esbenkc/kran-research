"""Stream one Qwen3 layer at a time. Run only on the laptop."""
import hashlib, time, resource, json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoConfig, AutoTokenizer
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding
from huggingface_hub import snapshot_download
from safetensors import safe_open
from score import OUT, E, PANEL, REF, save, gate, parity, report, arms

DEV="mps"
REV="b968826d9c46dd6066d109eabc6255188de91218"
MODEL="Qwen/Qwen3-8B"

class Cache:
    """One layer. Capture after RoPE or prepend the shared, immutable K,V."""
    def __init__(self, prefix=None, key=None):
        self.prefix,self.key=prefix,key

    def update(self,k,v,*args,**kwargs):
        if self.prefix is None:
            self.k,self.v=k,v
            return k,v
        pk,pv=self.prefix.k,self.prefix.v
        pk,pv=[x.expand(k.shape[0],-1,-1,-1) for x in (pk,pv)]
        if self.key is not None:
            pk=torch.cat([self.key,pk[:,:,1:]],dim=2)
        return torch.cat([pk,k],2),torch.cat([pv,v],2)

def mask_for(h,n):
    # All real queries see every prefix key and only the causal statement triangle.
    # Right pads follow all measured queries, so cannot influence them.
    q=h.shape[1]
    return (torch.arange(q+n,device=h.device)[None,:] <=
            n+torch.arange(q,device=h.device)[:,None])[None,None]

class Weights:
    def __init__(self):
        self.path=Path(snapshot_download(MODEL,revision=REV,allow_patterns=["*.safetensors","*.json","*.txt"]))
        self.files={}
        for path in self.path.glob("*.safetensors"):
            with safe_open(path,"pt") as f:
                self.files.update({k:path for k in f.keys()})

    def get(self,k):
        with safe_open(self.files[k],"pt") as f:
            return f.get_tensor(k)

class Runner:
    def __init__(self):
        self.w=Weights()
        self.cfg=AutoConfig.from_pretrained(self.w.path)
        self.cfg._attn_implementation="sdpa"
        self.rot=Qwen3RotaryEmbedding(self.cfg).to(DEV)
        tok=AutoTokenizer.from_pretrained(self.w.path)
        self.pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        rows=json.loads((REF/"split.json").read_text())
        self.ids=[tok(r["text"],add_special_tokens=False)["input_ids"] for r in rows]
        self.cp=np.array([len(x)-2 if tok.decode([x[-1]])=="." else len(x)-1 for x in self.ids])
        assert len(rows)==2992 and max(map(len,self.ids))<=32 and (self.cp.min(),self.cp.max())==(6,18)
        self.texts={}
        for a,f,digest in [("A","pg11.txt","08b06d4682077b692d3d802d705f723d0f71073b5b07965c4d7c9f02eceecc7b"),
                           ("B","pg1342.txt","c9118a2703dc9625b515203c0bdeaa037aecb0448f0c9b09135930a1688581d0")]:
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest
            self.texts[a]=tok(Path(f).read_text(),add_special_tokens=False)["input_ids"][:2048]
            assert len(self.texts[a])==2048
        used=torch.tensor(sorted(set([self.pad]+sum(self.texts.values(),[])+[t for x in self.ids for t in x])))
        self.emb=self.w.get("model.embed_tokens.weight")[used]
        self.remap=torch.full((int(used.max())+1,),-1,dtype=torch.long)
        self.remap[used]=torch.arange(len(used))
        self.layer=Qwen3DecoderLayer(self.cfg,0).to(torch.bfloat16).to(DEV).eval()
        self.norm=Qwen3RMSNorm(self.cfg.hidden_size,eps=self.cfg.rms_norm_eps).to(torch.bfloat16).to(DEV).eval()
        self.norm.weight.copy_(self.w.get("model.norm.weight").to(DEV))
        self.keys=[]
        self.panel=np.load(REF/"panel.npz")
        assert list(self.panel["readouts"])==PANEL
        save("inputs.json",dict(model=MODEL,revision=REV,torch=torch.__version__,numpy=np.__version__,
            prefix=self.texts,ids=self.ids,country=self.cp.tolist(),rows=E.tolist(),panel=PANEL))

    def state(self,seq,offset,n):
        length=max(map(len,seq))
        x=torch.tensor([s+[self.pad]*(length-len(s)) for s in seq])
        h=self.emb[self.remap[x]].to(DEV)
        pos=torch.arange(length,device=DEV)[None]+offset
        if n:
            mask=mask_for(h,n)
        else:
            am=(torch.arange(length)[None]<torch.tensor(list(map(len,seq)))[:,None]).long().to(DEV)
            mask=create_causal_mask(config=self.cfg,inputs_embeds=h,attention_mask=am,
                                    past_key_values=None,position_ids=pos)
        return [h,dict(attention_mask=mask,position_ids=pos,position_embeddings=self.rot(h,pos),use_cache=False)]

    def run(self,name,prefix=(),shift=0,patch=False,direct=False):
        dest=OUT/(name+".npz")
        if dest.exists() and (name!="bare" or all((OUT/(a+".npz")).exists() for a in ("keyA","keyB"))):
            return
        start=time.monotonic()
        rows=E[:1] if direct else E
        bare=name=="bare"
        selected=np.arange(len(self.ids)) if bare else rows
        order=selected[np.argsort([len(self.ids[i]) for i in selected])]
        n=len(prefix)
        p=self.state([prefix],0,0) if n and not direct else None
        batches=[]
        for j in range(0,len(order),32):
            ix=order[j:j+32]
            seq=[list(prefix)+self.ids[i] if direct else self.ids[i] for i in ix]
            batches.append((ix,self.state(seq,0 if direct else n+shift,0 if direct else n)))
        scores={}
        changed=[]
        for li in range(37):
            if li<36:
                for k,w in self.layer.named_parameters():
                    src=self.w.get(f"model.layers.{li}.{k}")
                    assert w.shape==src.shape and w.dtype==src.dtype
                    w.copy_(src.to(DEV))
                pre=Cache() if p else None
                if p:
                    p[0]=self.layer(p[0],past_key_values=pre,**p[1])
                if bare:
                    keys=torch.empty((len(selected),self.cfg.num_key_value_heads,1,self.cfg.head_dim),dtype=torch.bfloat16)
                if patch:
                    diff=(self.keys[li][E].float()-pre.k[:,:,:1].cpu().float()).abs().flatten(1).amax(1)
                    changed.append(int((diff>0).sum()))
                for ix,b in batches:
                    c=Cache(pre,self.keys[li][ix].to(DEV) if patch else None)
                    b[0]=self.layer(b[0],past_key_values=c,**b[1])
                    if bare:
                        keys[ix]=c.k[:,:,:1].cpu()
                if bare:
                    self.keys.append(keys)
            else:
                for ix,b in batches:
                    b[0]=self.norm(b[0])
            torch.mps.synchronize()
            if li+1 in PANEL:
                key=f"tok{li+1}"
                X=np.empty((len(selected),self.cfg.hidden_size),np.float16)
                for ix,b in batches:
                    cp=torch.as_tensor(self.cp[ix]+(n if direct else 0),device=DEV)
                    X[np.searchsorted(selected,ix)]=b[0][torch.arange(len(ix),device=DEV),cp].float().cpu().numpy()
                assert np.isfinite(X).all()
                f=self.panel
                s=((X.astype(np.float32)-f[key+"__mu"])/f[key+"__sd"])@f[key+"__w"]+float(f[key+"__b"])
                scores[key]=s[np.searchsorted(selected,rows)]
            rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9
            if li%6==0:
                print(name,li,round(time.monotonic()-start,1),rss,torch.mps.driver_allocated_memory()/1e9,flush=True)
            if rss>24 or torch.mps.driver_allocated_memory()>22e9:
                raise MemoryError(name)
        if dest.exists():
            with np.load(dest) as old:
                assert all(np.array_equal(old[k],v) for k,v in scores.items())
        tmp=dest.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f,rows=rows,panel=PANEL,country=self.cp[rows]+n,position=self.cp[rows]+n+shift,
                     prefix=np.asarray(prefix,dtype=int),changed=changed,seconds=time.monotonic()-start,
                     peak_rss_gb=rss,**scores)
        tmp.replace(dest)

@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    r=Runner()
    r.run("bare")
    if not gate():
        print("STOP midterm")
        return
    for a in "AB":
        r.run(a+"2048",r.texts[a])
        r.run("direct"+a+"2048",r.texts[a],direct=True)
        if not parity(a+"2048"):
            print("STOP parity",a)
            return
    for a in "AB":
        for n in (512,1024):
            r.run(a+str(n),r.texts[a][:n])
    for n in (512,1024,2048):
        r.run("shift"+str(n),shift=n)
    r.run("repeat2048",r.texts["A"][:1]*2048)
    for a in "AB":
        r.run("key"+a,r.texts[a],patch=True)
    report()

if __name__=="__main__":
    main()
