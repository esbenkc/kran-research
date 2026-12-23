"""Run in projects/guarded-erase with the directory containing the two archived arrays."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
for build,ref in json.loads(Path('inputs/cache_sha.json').read_text()).items():
    path=Path(sys.argv[1])/f'{build}_rec_tail.npy'
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):
            h.update(chunk)
    assert h.hexdigest()==ref
    full=np.load(path,mmap_mode='r')
    for split,start,n in [('dev',382,64),('test',446,200)]:
        for i in range(0,n,64):
            p=f'inputs/{split}_{build}_{i:04}.npy'
            part=np.load(p,mmap_mode='r')
            refpart=full[start+i:start+min(i+64,n)]
            assert part.dtype==refpart.dtype and np.array_equal(part,refpart)
            print(p,part.shape,'exact')
