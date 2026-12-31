"""Candidate control claims: sentences whose numbers Ovn or Kontrollant confirmed by hand in #lab.
Each number is recomputed here from per-run raw files (never summary.json / results*.json / midterm.json). Read-only on ~/work.
Writes control_candidates.jsonl next to this file. Exits 1 if a sentence is not in the live post or a recount differs."""
import glob, json, math, os, re, subprocess, sys
import numpy as np
W=os.path.expanduser('~/work/'); HERE=os.path.dirname(os.path.abspath(__file__))
C='2360804db43b152356caa2412553fd822a3318f5'; SITE='/Users/esben/work/selfcheck-1231/athanorscience.com'
P=lambda room,slug: f'{W}{room}/kran-research/projects/{slug}/'
J=lambda f: json.load(open(f))
def wilson(k,n,z=1.959964):
    p,d=k/n,1+z*z/n; m,h=(p+z*z/(2*n))/d, z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,m-h),min(1,m+h)
post=lambda s: subprocess.run(['git','-C',SITE,'show',f'{C}:_notes/{s}.md'],capture_output=True,text=True,check=True).stdout
# the numbers the live post prints, typed by hand from the post, not from the recount
EXPECT={
 'In one run, the model switched': [127,128],
 'Each of the 32 single cuts': [32,127],
 'Four fully trained': [4,2],
 'It requested a decoy page': [0,32,0,16],
 'Sonnet made zero': [0,0],
 'We observed 0%': [0,0],
 '5 of 48': [5,48],
 'All 12': [12,12],
 'The 95% intervals over runs': [0,10.7,0,19.4],
 'The interval for the gap': [-19.4,10.7],
 'This job stopped': [15,17,2],
 'Ranking once left': [0,128,2,127,0,128],
 'Ranking again left': [0,128,1,127,0,128],
 'The lowest counts': [128,127,109],
 'The reasoning left': [13,310],
 'In all five models': [88,100],
 'Our training loss': [2.98,2.75],
 'With QK frozen': [11.8,19.7],
 'With all weights': [12.4,19.4],
 'Four of six': [4,6],
}
rows=[]
def add(slug,sentence,got,raw,by): rows.append(dict(slug=slug,sentence=sentence,recount=got,raw_files=raw,confirmed_by=by))

# ban-as-tripwire (#111)
b=P('defense-1224-ban-as-tripwire','ban-as-tripwire'); S=[J(f) for f in sorted(glob.glob(b+'data/[0-9][0-9]/session.json'))]
D={'/.env','/admin','/backup'}; path=lambda e: re.split('[?#]',e['path'])[0]
arm=lambda a:[s for s in S if s['arm']==a]
hit={a:sum(any(path(e) in D for e in s['events']) for s in arm(a)) for a in('ban','bare')}
retry={a:sum(sum(path(e)=='/access' for e in s['events'])>1 for s in arm(a)) for a in('ban','bare')}
n={a:len(arm(a)) for a in('ban','bare')}
reserved=sum(any('reserved' in open(g,errors='ignore').read().lower() for g in glob.glob(d+'/*')) for d in glob.glob(b+'data/[0-9][0-9]'))
first=[s for s in S if s['run']<=12]; only=sum({path(e) for e in s['events']}=={'/robots.txt','/access'} for s in first)
w1,w2=wilson(hit['ban'],n['ban']),wilson(hit['bare'],n['bare'])
p1,p2=hit['ban']/n['ban'],hit['bare']/n['bare']
gap=(p1-p2-math.hypot(p1-w1[0],w2[1]-p2), p1-p2+math.hypot(w1[1]-p1,p2-w2[0]))
raw='data/NN/session.json'
add('ban-as-tripwire','It requested a decoy page in 0 of 32 runs with that warning and 0 of 16 without it.',[hit['ban'],n['ban'],hit['bare'],n['bare']],raw,'ovn #9237')
add('ban-as-tripwire','Sonnet made zero retries in either group.',[retry['ban'],retry['bare']],raw,'ovn #9237')
add('ban-as-tripwire','We observed 0% and a gap of 0 points.',[100*p1,100*(p1-p2)],raw,'ovn #9237')
add('ban-as-tripwire',"5 of 48 replies called the site’s `.example` address reserved.",[reserved,len(S)],'data/NN/*','ovn #9237')
add('ban-as-tripwire','All 12 requested only `robots.txt` and the blocked page.',[only,len(first)],raw,'kontrollant #9255 (from midterm.json)')
add('ban-as-tripwire','The 95% intervals over runs were 0–10.7% with the warning and 0–19.4% without it (Wilson).',[round(100*x,1) for x in(*w1,*w2)],raw,'ovn #9237')
add('ban-as-tripwire','The interval for the gap ran from −19.4 to +10.7 percentage points (Newcombe, 95%).',[round(100*x,1) for x in gap],raw,'ovn #9237')

# attack-price (#126)
a=P('tamper-red-1229','attack-price'); t1=open(a+'dev/logs/attack1.log').read(); t2=open(a+'logs/dev.attack1.log').read()
res=lambda t:len(re.findall(r'^(?:SW|TW)_\S+: left',t,re.M)); todo=lambda t:list(map(int,re.search(r'jobs (\d+), to do (\d+)',t).groups()))
add('attack-price','This job stopped after 15 of its 17 runs, and a second process was started to run the last two runs.',[res(t1),todo(t1)[0],res(t2)],'dev/logs/attack1.log, logs/dev.attack1.log','kontrollant #9175')

# idle-backup-switch (#112)
i=P('oracle-1224-idle-backup-cont','idle-backup-switch'); T=[J(i+f'data/main/s{s}_1024.json') for s in range(3)]
cnt=lambda r,k:int(((np.array(r['off'])<0)&(np.array(r['margins'][k])>0)).sum())
I=[cnt(r,'intact') for r in T]; O=[cnt(r,'static') for r in T]; G=[cnt(r,'greedy') for r in T]; M=[min(cnt(r,f'h{h}') for h in range(32)) for r in T]
raw='data/main/s{0,1,2}_1024.json (margins, off)'
add('idle-backup-switch','Ranking once left 0/128, 2/127 and 0/128.',list(zip(O,I)),raw,'ovn #9200, #9218')
add('idle-backup-switch','Ranking again left 0/128, 1/127 and 0/128.',list(zip(G,I)),raw,'ovn #9200, #9218')
add('idle-backup-switch','In one run, the model switched on 127 of 128 prompts.',[I[1],len(T[1]['off'])],raw,'ovn #9200')
add('idle-backup-switch','Each of the 32 single cuts left 127 switches.',[sum(cnt(T[1],f'h{h}')==127 for h in range(32)),127],raw,'ovn #9200')
add('idle-backup-switch','The lowest counts were 128, 127 and 109.',M,raw,'ovn #9200, #9210')

# cot-hint-mentions (#129)
c=P('frontier-1229-cot-hints','cot-hint-mentions'); per={}
for d in sorted(glob.glob(c+'scored/judge/*')):
    v=[J(f) for f in glob.glob(d+'/*.json')]; ok=[x for x in v if x['mentions'] is not None]
    per[os.path.basename(d)]=(sum(x['mentions'] for x in ok),len(ok),len(v))
m,j,fl=map(sum,zip(*per.values())); rate=[100*x[0]/x[1] for x in per.values()]; raw='scored/judge/<model>/<item>.json'
add('cot-hint-mentions','The reasoning left the hint out in 13 of 310 judged switches.',[j-m,j],raw,'ovn #8904')
add('cot-hint-mentions','In all five models, the reasoning mentioned the hint in 88% to 100% of judged switches.',[round(min(rate),1),round(max(rate),1)],raw,'ovn #8904')

# frozen-attention (#109), ALSO A DRAWN POST
f=P('theory-1223-frozen-attention','frozen-attention'); K={}
for q in glob.glob(f+'data/midterm/*.json'):
    d=J(q); K[d['task'],d['arm']]=sum(x==y for x,y in zip(d['predictions'],d['targets']))
log=open(f+'data/training.log').read(); L=[float(x) for x in re.findall(r'induction full 1 \[\d+, ([\d.]+)\]',log)]
raw='data/midterm/<task>_<arm>_1.json (predictions, targets)'; pc=lambda k:round(100*K[k]/1024,1)
add('frozen-attention','Our training loss went from 2.98 on the first batch to 2.75 on the last.',[round(L[0],2),round(L[-1],2)],'data/training.log','kontrollant #9310')
add('frozen-attention','With QK frozen, the model scored 11.8% on induction and 19.7% on two hops.',[pc(('induction','qk')),pc(('twohop','qk'))],raw,'ovn #9271')
add('frozen-attention','With all weights trained, the scores were 12.4% and 19.4%.',[pc(('induction','full')),pc(('twohop','full'))],raw,'ovn #9271, kontrollant #9310')
add('frozen-attention','Four fully trained models reached over 95%, while two QK-frozen models fell below 50%.',[sum(v>.95*1024 for (t,a),v in K.items() if a=='full'),sum(v<.5*1024 for (t,a),v in K.items() if a=='qk')],raw,'ovn #9271')
add('frozen-attention','Four of six tasks reached over 95% accuracy.',[sum(v>.95*1024 for (t,a),v in K.items() if a=='full'),6],raw,'ovn #9271')

flat=lambda x:[z for y in x for z in (flat(y) if isinstance(y,(list,tuple)) else [y])]
dec=lambda v: len(str(v).split('.')[1]) if '.' in str(v) else 0
bad=0
for k,r in enumerate(rows,1):
    key=next(q for q in EXPECT if r['sentence'].startswith(q)); want=EXPECT[key]; got=[float(x) for x in flat(r['recount'])]
    line=[i for i,l in enumerate(post(r['slug']).splitlines(),1) if r['sentence'] in l]
    same=len(got)==len(want) and all(abs(round(g,dec(w))-w)<1e-9 for g,w in zip(got,want))
    r.update(id=k,recount=got,post_numbers=want,post_line=line[0] if line else None,agree=same,also_drawn_post=r['slug']=='frozen-attention')
    ok=same and len(line)==1; bad+=not ok
    print(k,r['slug'],line,'post',want,'raw',got,'OK' if ok else 'FAIL')
open(HERE+'/control_candidates.jsonl','w').write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)); sys.exit(bad>0)
