"""Vera: sign consistency of the two split terms and the push/net ratio at the frozen 256 grain (reads vera_rebuild.json)."""
import json
R = json.load(open('vera_rebuild.json'))
for r, v in R.items():
    rows = v['rows']
    print(r[:9], 'GR<0 in', sum(x['GR'] < 0 for x in rows), '/32; KL>0 in', sum(x['KL'] > 0 for x in rows),
          '/32; sum|TR|/sum|dS| %.0f' % (sum(abs(x['TR']) for x in rows) / sum(abs(x['dS']) for x in rows)))
