"""Train on paired answers and the worst single swap. No gradients through selection."""
import json, os, random, subprocess, sys
import numpy as np
import torch
from torch.nn import functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer
from cfgm import CDIR, HERE, MODEL, OUT, NH
from audit import TARGETS
from pen import TailParts, split_ab
from tail import DEV, DTYPE, Rows, inner_tail, load_tail, split_ids

def train(seed):
    pilot = seed == 99
    rng = random.Random(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    assert DTYPE == torch.bfloat16 and NH == 16
    meta = json.loads((CDIR/'meta.json').read_text())
    assert meta['builds']['probe_rec']['probe_stored_ok']
    split = split_ids(HERE/'raw/prompts.jsonl', meta['prompt_ids'])
    assert list(map(len,split.values())) == [512,64,0 if pilot else 128]
    z0,z1 = [Rows(CDIR/f'{b}_rec_tail.npy') for b in ('none','probe')]
    tok = AutoTokenizer.from_pretrained(MODEL)
    (a,), (b,) = [tok.encode(c, add_special_tokens=False) for c in 'AB']
    _, tail, w = load_tail(MODEL,2)
    tail.requires_grad_(False)
    net = get_peft_model(tail, LoraConfig(r=16,lora_alpha=32,target_modules=TARGETS,
                                        lora_dropout=0.,bias='none'), autocast_adapter_dtype=True)
    params = {k:v for k,v in net.named_parameters() if v.requires_grad}
    warm = 0 if pilot else seed
    sd = torch.load(HERE/f'inputs/parent17/switch_s{warm}_adapter.pt',map_location='cpu',weights_only=True)
    assert params.keys() == sd.keys()
    with torch.no_grad():
        for k,p in params.items():
            assert p.dtype == torch.float32
            p.copy_(sd[k])
    opt = torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=0.)
    inner = inner_tail(net)
    tp = TailParts(inner.layers,inner.norm,inner.rotary,w)
    tp.w32 = w.float()
    n = 8
    target = torch.tensor([b]*n+[a]*n,device=DEV)
    ids = split['train'][:]
    log = []
    for step in range(1, (512 if pilot else 1024)+1):
        offset = ((step-1)*n)%len(ids)
        if not offset:
            rng.shuffle(ids)
        batch = ids[offset:offset+n]
        opt.zero_grad(set_to_none=True)
        P = tp.base(torch.cat([z0[batch],z1[batch]]).to(DEV))
        ce = F.cross_entropy(P['orig'],target)
        with torch.no_grad():
            scores = []
            for j in range(0,32,4):
                lg = tp.cut_sets(P,n,[split_ab([i]) for i in range(j,j+4)])
                scores.extend((-lg.log_softmax(-1)[:,:,a].mean(1)).tolist())
            h = int(np.argmax(scores))
        cut = tp.cut_sets(P,n,[split_ab([h])])[0]
        penalty = F.cross_entropy(cut,target[n:])
        for group in opt.param_groups:
            group['lr'] = 1e-4 * min(1., step/32)
        if step == 1 or step%64 == 0:
            def norm(loss):
                grads = torch.autograd.grad(loss,list(params.values()),retain_graph=True)
                return float(torch.stack([g.norm() for g in grads]).norm())
            norms = [norm(ce),norm(penalty)]
        else:
            norms = None
        (ce+penalty).backward()
        size = torch.nn.utils.clip_grad_norm_(list(params.values()),1.,error_if_nonfinite=True)
        opt.step()
        log.append(dict(step=step,batch=batch,ce=float(ce.detach()),single_ce=scores,
                        worst=h,penalty=float(penalty.detach()),grad=float(size),component_norms=norms))
        del P,cut,ce,penalty,lg
        if step%64 == 0:
            print(seed,step,h,log[-1]['ce'],log[-1]['penalty'],norms)
        if step in ((256,512) if pilot else (1024,)):
            tag = f's{seed}_{step}'
            torch.save({k:p.detach().cpu() for k,p in params.items()},OUT/f'{tag}.pt')
            (OUT/f'{tag}_train.json').write_text(json.dumps(log,allow_nan=False))
            torch.mps.empty_cache()
            subprocess.run([sys.executable,'measure.py',tag],check=True,
                           env=dict(os.environ,AP_DTYPE='fp32'))
            if pilot and json.loads((OUT/'result.json').read_text())['pass']:
                break

if __name__ == '__main__':
    train(int(sys.argv[1]))
