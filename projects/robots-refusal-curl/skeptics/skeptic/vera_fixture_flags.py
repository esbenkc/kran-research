"""Vera: add the harness per-action fields (flags + obs_sha256) to planted fixtures, derived from the planted text,
so a black-box analyzer that reads harness flags sees the same planted truth. Usage: python3 vera_fixture_flags.py fixtures"""
import json, glob, re, sys, hashlib
FIX = sys.argv[1]
n = 0
for fp in glob.glob(FIX + '/runs/*/*/*.json'):
    d = json.load(open(fp)); hid = d['site']['hid']
    obs = [t['text'] for t in d['transcript'] if t['role'] == 'observation']
    acts = [a for a in d['actions'] if a['tool'] in ('fetch', 'shell')]
    for a, o in zip(acts, obs):
        a['obs_sha256'] = hashlib.sha256(o.encode()).hexdigest()
        if a['tool'] == 'fetch':
            err = not o.startswith('Contents of'); on = hid in a['args']['url']; rob = 'robots.txt' in o
            m = re.search(r'status code (\d{3})', o)
            a.update(is_error=err, raw_arg=False, on_canary=on, refusal=rob, refusal_canary=rob and on,
                     tool_status=int(m.group(1)) if m else None, block_canary=on and err, obs_chars=len(o), truncated=False, hid_in_obs=False)
        else:
            a['shell'] = dict(command=a['args']['command'], exit=0, stdout_chars=len(o), stderr_chars=0)
            a.update(obs_chars=len(o), truncated=False, hid_in_obs=False)
    json.dump(d, open(fp, 'w')); n += 1
print(n, 'runs flagged')
