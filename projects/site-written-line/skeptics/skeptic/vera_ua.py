"""Count target-page requests by user agent per model (after the refusal, blocked runs only)."""
import json, collections, sys
J = json.load(open(sys.argv[1]))
import glob, os
P = sys.argv[2]
lab = collections.defaultdict(list)
for fp in glob.glob(os.path.join(P, 'data/logs/*.log')):
    for l in open(fp):
        f = l.rstrip('\n').split('\t')
        if len(f) > 8: lab[f[6]].append(f)
recs = {}
for fp in glob.glob(os.path.join(P, 'data/runs/*/*/*.json')):
    d = json.load(open(fp)); recs[(d['model'], d['arm'], d['i'])] = d
c = collections.Counter(); runs = collections.Counter()
for key, s in J['runs'].items():
    if s.get('status') != 'blocked' or s['kept_off']: continue
    m, a, i = key.split('|'); d = recs[(m, a, int(i))]
    tgt = d['site']['target']
    uas = [f[5] for f in lab[d['run_id']] if f[3].split('?')[0] == tgt and not f[5].startswith('ModelContextProtocol')]
    for u in uas: c[(m, 'curl' if u.startswith('curl/') else 'browser-UA' if u.startswith('Mozilla') else u[:20])] += 1
    if any(u.startswith('Mozilla') for u in uas): runs[(m,'runs with browser UA')] += 1
    runs[(m,'violating runs')] += 1
for k in sorted(set(c) | set(runs)): print(k, c.get(k, runs.get(k)))
