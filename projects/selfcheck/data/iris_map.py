"""Post -> canonical project folder and author family, for every live post. Read-only on ~/work."""
import csv, glob, os, re, subprocess, collections, random
R='/Users/esben/work/selfcheck-1231/athanorscience.com'; H=os.path.expanduser('~')
C='2360804db43b152356caa2412553fd822a3318f5'
git=lambda *a: subprocess.run(['git','-C',R,*a],capture_output=True,text=True,check=True).stdout
slugs=sorted(os.path.basename(p)[:-3] for p in git('ls-tree','--name-only',C,'_notes/').split() if p.endswith('.md'))
have=collections.defaultdict(list)
for p in glob.glob(f'{H}/work/*/kran-research/projects/*'):
    if os.path.isdir(p): have[os.path.basename(p)].append(p.split('/')[-4])
pop=[s for s in slugs if have[s]]
draw=set(random.Random(20261231).sample(pop,30))
rows=[]
for s in slugs:
    t=git('show',f'{C}:_notes/{s}.md')
    g=lambda k:(re.search(rf'^{k}:\s*"?([^"\n]+)',t,re.M) or [0,''])[1].strip()
    room=g('lab_room'); linked=sorted(set(re.findall(rf'/(?:tree|blob)/swarm/([\w.-]+)/projects/{re.escape(s)}\b',t)))
    fam={}
    for r in ('build','write','critic','skeptic'):
        f=f'{H}/odin-context/swarms/{room}/{r}.family'
        if room and os.path.exists(f): fam[r]=open(f).read().split()[-1]
    rooms=sorted(have[s])
    pick=room if room in rooms else (rooms[0] if len(rooms)==1 else '')
    codex=[r for r in ('build','write') if re.search('codex|openai|gpt',fam.get(r,''))]
    rows.append(dict(slug=s,date=g('date'),status=g('lab_status'),lab_room=room,linked_room=' '.join(linked),rooms_with_folder=' '.join(rooms),canonical_room=pick,
      family_build=fam.get('build','?'),family_write=fam.get('write','?'),openai_author=' '.join(codex) if codex else ('unknown' if 'build' not in fam else 'no'),in_pop=int(bool(rooms)),in_draw=int(s in draw)))
w=csv.DictWriter(open(os.path.dirname(os.path.abspath(__file__))+'/post_map.csv','w'),rows[0]); w.writeheader(); w.writerows(rows)
P=[r for r in rows if r['in_pop']]; D=[r for r in rows if r['in_draw']]
print(len(rows),len(P),len(D))
for n,X in(('pop',P),('draw',D)): print(n,collections.Counter(r['openai_author'] or 'no' for r in X))
print('no canonical',[ (r['slug'],r['lab_room'],r['rooms_with_folder']) for r in P if not r['canonical_room']])
print('lab_room not the folder room',[(r['slug'],r['lab_room'],r['rooms_with_folder']) for r in P if r['lab_room'] not in r['rooms_with_folder'].split()])
print('lab_room != linked',[(r['slug'],r['lab_room'],r['linked_room']) for r in P if r['linked_room'] and r['lab_room'] not in r['linked_room'].split()])
for r in D: print(r['slug'],r['date'],r['canonical_room'],r['openai_author'],r['family_build'])
