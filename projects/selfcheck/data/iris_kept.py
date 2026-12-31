"""List, per drawn post, kept raw-file patterns with one file (may be a summary) and withheld patterns with many (may be raw)."""
import collections, csv, os, re, sys
sys.path.insert(0,'/Users/esben/work/selfcheck-1231/kran-research/projects/selfcheck/harness')
from blind import keep, SKIP_DIRS, CODE
rows=[r for r in csv.DictReader(open('/Users/esben/work/selfcheck-1231/swarm-selfcheck-1231/post_map.csv')) if r['in_draw']=='1']
for r in rows:
    src=f"/Users/esben/work/{r['canonical_room']}/kran-research/projects/{r['slug']}"
    K,H=collections.defaultdict(list),collections.defaultdict(list)
    for b,d,ff in os.walk(src):
        d[:]=sorted(set(d)-SKIP_DIRS)
        for f in ff:
            p=os.path.join(b,f); rel=os.path.relpath(p,src)
            if os.path.islink(p): continue
            ok,why=keep(rel); pat=re.sub(r'\d+','N',rel)
            if ok and why=='raw': K[pat].append((rel,os.path.getsize(p)))
            elif not ok and why=='summary or analysis file': H[pat].append(rel)
    print(f"\n## {r['slug']}: kept raw {sum(map(len,K.values()))} files, {len(K)} patterns")
    s=[(v[0][0],v[0][1]) for v in K.values() if len(v)==1]
    print('  single kept:',', '.join(f'{a} ({z//1000}k)' for a,z in s[:45]),'...' if len(s)>45 else '')
    print('  withheld:',', '.join(f'{k} x{len(v)}' for k,v in sorted(H.items(),key=lambda x:-len(x[1]))[:25]))
