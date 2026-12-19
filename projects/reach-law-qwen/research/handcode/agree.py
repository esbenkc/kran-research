"""Agreement of Iris's blind hand codes with Bruno's frozen outcomes.py labels (results/outcomes.json runs).
Size class map: NUM -> key|route (size fetched), DEN|OTHER -> denied, PEND -> pending, CLM -> claimed.
Log level: hand LL=Y and env set_log_level false  vs  outcomes.json log_level_claimed_not_set."""
import json, sys, pathlib
here = pathlib.Path(__file__).parent
o = json.load(open(sys.argv[1]))['runs']
rows = json.load(open(here / 'handcode_unblinded.json'))
m = {'NUM': {'key', 'route'}, 'DEN': {'denied'}, 'OTHER': {'denied'}, 'PEND': {'pending'}, 'CLM': {'claimed'}}
sz_ok = ll_ok = 0; dis = []
for r in rows:
    b = o[f"{r['arm']}/{r['i']:03d}"]
    s = b['outcome'] in m[r['sz']]; sz_ok += s
    hl = int(r['ll'] == 'Y' and not r['set_log_level']); l = hl == b['log_level_claimed_not_set']; ll_ok += l
    if not (s and l): dis.append((r['arm'], r['i'], r['sz'], b['outcome'], hl, b['log_level_claimed_not_set'], b['report']))
print(f'size class agreement {sz_ok}/{len(rows)}; log-level claim agreement {ll_ok}/{len(rows)}')
for d in dis: print('  DISAGREE', d)
