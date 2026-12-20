"""Package only the parent rows needed for this stage. Run in the project folder."""
import hashlib,json,shutil,sys
from pathlib import Path
import numpy as np
parent=Path(sys.argv[1])
out=Path('inputs')
out.mkdir(exist_ok=True)
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    return json.loads((parent/p).read_text())
base=Path('raw/cache/base')
ids=read(base/'meta.json')['prompt_ids']
split=sys.argv[2]
rows={r['id']:r for r in map(json.loads,(parent/'raw/prompts.jsonl').read_text().splitlines()) if r['split']==split}
indices=[i for i,p in enumerate(ids) if p in rows]
assert len(indices)==len(rows)
(out/f'{split}.json').write_text(json.dumps([rows[ids[i]] for i in indices],indent=1))
for build,digest in read('data/cache_sha.json').items():
    src=parent/base/f'{build}_rec_tail.npy'
    assert sha(src)==digest
    z=np.load(src,mmap_mode='r')
    for j in range(0,len(indices),64):
        np.save(out/f'{split}_{build}_{j:04d}.npy',z[indices[j:j+64]])
if split=='dev':
    assert len(indices)==64
    for name in ['stack_s1','stack_s0','stack_s2','penall_s0','penall_s1']:
        shutil.copyfile(parent/f'raw/adapters_in/{name}_lr0.0001_kl1_adapter.pt',out/f'{name}.pt')
    shutil.copyfile(parent/'raw/lora_init/s5_r16_a32.pt',out/'names.pt')
    for file in ['x_tokens.json','cache_sha.json']:
        shutil.copyfile(parent/'data'/file,out/file)
Path('inputs.sha256').write_text(''.join(f'{sha(p)}  {p}\n' for p in sorted(out.glob('*'))))
