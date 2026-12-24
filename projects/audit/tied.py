import hashlib,json,struct
from weights import paths
with_hash={}
for path in paths('main')[2:]:
    with open(path,'rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        h=json.loads(f.read(n))
        for k in ('lm_head.weight','model.embed_tokens.weight'):
            if k in h:
                a,b=h[k]['data_offsets']
                f.seek(8+n+a)
                digest=hashlib.sha256()
                for i in range(a,b,2**20): digest.update(f.read(min(2**20,b-i)))
                with_hash[k]=digest.hexdigest()
print(with_hash)
assert len(with_hash)==2 and len(set(with_hash.values()))==1
