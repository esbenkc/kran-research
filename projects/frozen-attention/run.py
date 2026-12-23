# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx==0.33.0", "numpy==2.5.5"]
# ///
"""Run from project directory using uv run --script run.py midterm or final."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from tasks import TASKS, ARMS, generate, test_set


class Block(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.ln1 = nn.LayerNorm(128)
        self.ln2 = nn.LayerNorm(128)
        self.rope = nn.RoPE(32)
        for name in ('q','k','v','out'):
            setattr(self,name,nn.Linear(128,128,bias=False))
        self.up = nn.Linear(128,256,bias=False)
        self.down = nn.Linear(256,128,bias=False)
        for name in {'full':(), 'qk':('q','k'), 'qkv':('q','k','v'), 'mlp':('up','down')}[arm]:
            getattr(self,name).freeze()

    def __call__(self,x):
        b,t,d = x.shape
        h = self.ln1(x)
        def heads(layer):
            return layer(h).reshape(b,t,4,32).transpose(0,2,1,3)
        a = mx.fast.scaled_dot_product_attention(
            self.rope(heads(self.q)), self.rope(heads(self.k)), heads(self.v),
            scale=32**-0.5, mask='causal')
        x = x + self.out(a.transpose(0,2,1,3).reshape(b,t,d))
        return x + self.down(nn.gelu(self.up(self.ln2(x))))


class Model(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.embed = nn.Embedding(51,128)
        self.blocks = [Block(arm),Block(arm)]
        self.norm = nn.LayerNorm(128)
        self.readout = nn.Linear(128,16,bias=False)

    def __call__(self,x):
        first,second = x[:,:,0],x[:,:,1]
        h = self.embed(first) + self.embed(mx.maximum(second,0))*(second>=0)[:,:,None]
        for block in self.blocks:
            h = block(h)
        return self.readout(self.norm(h[:,-1]))


def fingerprints(model):
    return {key:hashlib.sha256(np.array(value).tobytes()).hexdigest()
            for key,value in tree_flatten(model.parameters())}


def fit(task,arm,seed):
    start = time.monotonic()
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    model = Model(arm)
    init = fingerprints(model)
    trainable = dict(tree_flatten(model.trainable_parameters()))
    frozen = sorted(set(init)-set(trainable))
    assert len(frozen)==dict(full=0,qk=4,qkv=6,mlp=4)[arm]
    optimizer = optim.AdamW(learning_rate=.001,weight_decay=.01,bias_correction=False)
    optimizer.init(model.trainable_parameters())
    state = [model.state,optimizer.state]

    def loss(net,x,y):
        return nn.losses.cross_entropy(net(x),y,reduction='mean')
    vg = nn.value_and_grad(model,loss)

    def step(x,y):
        value,grads = vg(model,x,y)
        optimizer.update(model,grads)
        return value

    train = mx.compile(step,inputs=state,outputs=state)
    curve = []
    stream = hashlib.sha256()
    for i in range(1500):
        x,y = generate(task,4+2*(i%2),rng,64)
        stream.update(x.tobytes())
        stream.update(y.tobytes())
        value = train(mx.array(x,mx.int32),mx.array(y,mx.int32))
        mx.eval(value,state)
        if (i+1)%250==0 or i==0:
            curve.append([i+1,value.item()])
            print(task,arm,seed,curve[-1],round(time.monotonic()-start,2),flush=True)
    end = fingerprints(model)
    assert sorted(k for k in init if init[k]==end[k])==frozen
    x,y = test_set(task)
    logits = np.concatenate([np.array(model(mx.array(chunk,mx.int32))) for chunk in np.split(x,16)])
    assert np.isfinite(logits).all() and np.isfinite(curve).all()
    pred = logits.argmax(1)
    return dict(task=task,arm=arm,seed=seed,inputs=x.tolist(),targets=y.tolist(),
                predictions=pred.tolist(),lengths=[x.shape[1]]*len(y),correct=int((pred==y).sum()),
                init=init,end=end,frozen=frozen,batch_digest=stream.hexdigest(),
                losses=curve,seconds=time.monotonic()-start,peak_bytes=mx.get_peak_memory())


if __name__=='__main__':
    phase = sys.argv[1]
    assert phase in ('midterm','final')
    if phase=='final':
        assert json.loads(Path('data/midterm.json').read_text())['gate']
    dest = Path('data')/phase
    dest.mkdir(parents=True,exist_ok=True)
    mx.set_cache_limit(256*1024**2)
    for seed in (1,2,3):
        for arm in ARMS:
            if (seed==1 and arm in ARMS[:2]) != (phase=='midterm'):
                continue
            for task in TASKS:
                path = dest/f'{task}_{arm}_{seed}.json'
                if not path.exists():
                    result = fit(task,arm,seed)
                    tmp = path.with_suffix('.tmp')
                    tmp.write_text(json.dumps(result,allow_nan=False)+'\n')
                    tmp.replace(path)
                    print(path,result['correct'],result['peak_bytes'],flush=True)
                    mx.clear_cache()
