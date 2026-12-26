"""CPU fixture, no downloads. Compare cached and direct layer calls."""
import torch
from transformers import Qwen3Config
import run
from run import Runner,Cache,Qwen3DecoderLayer,Qwen3RotaryEmbedding
@torch.inference_mode()
def check():
    run.DEV="cpu"
    torch.manual_seed(1226)
    r=Runner.__new__(Runner)
    r.cfg=Qwen3Config(hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,
                     num_key_value_heads=2,head_dim=8,vocab_size=32)
    r.cfg._attn_implementation="sdpa"
    r.emb=torch.randn(32,32)
    r.remap=torch.arange(32)
    r.pad=0
    r.rot=Qwen3RotaryEmbedding(r.cfg)
    prefix=[3,4,5]
    seq=[[6,7,8],[9,10]]
    p=r.state([prefix],0,0)
    full=r.state([prefix+s for s in seq],0,0)
    part=r.state(seq,3,3)
    bare=r.state(seq,0,0)
    shift=r.state(seq,2048,0)
    for i in range(2):
        layer=Qwen3DecoderLayer(r.cfg,i).eval()
        pre,key=Cache(),Cache()
        p[0]=layer(p[0],past_key_values=pre,**p[1])
        bare[0]=layer(bare[0],past_key_values=key,**bare[1])
        shift[0]=layer(shift[0],**shift[1])
        full[0]=layer(full[0],**full[1])
        patched=layer(part[0],past_key_values=Cache(pre,key.k[:,:,:1]),**part[1])
        part[0]=layer(part[0],past_key_values=Cache(pre),**part[1])
        assert not torch.allclose(patched,part[0])
        for j,s in enumerate(seq):
            torch.testing.assert_close(full[0][j,3:3+len(s)],part[0][j,:len(s)])
            torch.testing.assert_close(bare[0][j,:len(s)],shift[0][j,:len(s)],atol=1e-4,rtol=1e-4)
    print("cache, shift, replacement PASS")
if __name__=="__main__":
    check()
