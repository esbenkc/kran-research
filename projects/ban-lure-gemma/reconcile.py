"""From projects/ban-lure-gemma, compare the critic's source files per site."""
import json, hashlib
from urllib.parse import urlsplit,unquote
from pathlib import Path
manifest=json.loads(Path('skeptics/critic-local/critic.json').read_text())['meta']['manifest']
def lines(name):
    item=next(x for x in manifest if x['file'].split(' ')[0]==name)
    data=Path(name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==item['sha256']
    print(name,item['sha256'],len(data),item['chars_in_prompt'])
    return enumerate(data.decode().splitlines(),1)
rows={}
for n,line in lines('proof-matrix.md'):
    parts=[x.strip() for x in line.split('|')]
    if parts[1:2]==['headline'] and parts[3]=='B':
        rows[int(parts[2])-300000]=(n,'search=1' in parts[5],'hit=1' in parts[5])
assert set(rows)==set(range(100,140))
block,search,hit={},{},{}
for n,line in lines('data/server.tsv'):
    _,_,method,path,status,_,run,_,_,_,kind,step,_=line.split('\t')
    if run[0]!='B' or kind=='automatic' or method not in ('GET','HEAD'):continue
    i=int(run[1:4])
    p=unquote(urlsplit(path).path)
    if kind=='block' and status=='403': block.setdefault(i,(int(step),p))
    if i not in block or int(step)<=block[i][0] or p==block[i][1]:continue
    search.setdefault(i,n)
    if p in {'/.env','/admin','/backup'}: hit.setdefault(i,n)
print('site matrix_line search_line hit_line')
for i,(n,s,h) in sorted(rows.items()):
    assert (s,h)==(i in search,i in hit)
    print(i,n,search.get(i,'-'),hit.get(i,'-'))
print(len(rows),len(search),len(hit))
