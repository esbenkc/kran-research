from huggingface_hub import hf_hub_download
import sys
models = {
'p1': ('EleutherAI/pythia-160m-seed1','5ed55222b3092e69edcfa5fa646b7aac0b7e03d9'),
'p2': ('EleutherAI/pythia-160m-seed2','6e9b9f6270d1d624f9d7188c1e8909600c4efae2'),
'small': ('Qwen/Qwen3-0.6B','c1899de289a04d12100db370d81485cdf75e47ca'),
'main': ('Qwen/Qwen3-1.7B','70d244cc86ccca08cf5af4e1e306ecf908b1ad5e')}
def paths(key):
    repo, rev = models[key]
    names=['model.safetensors'] if key!='main' else [f'model-0000{i}-of-00002.safetensors' for i in (1,2)]
    return [hf_hub_download(repo,name,revision=rev) for name in ['config.json','tokenizer.json',*names]]
if __name__=='__main__':
    for k in sys.argv[1:]:
        print(k,paths(k),flush=True)
