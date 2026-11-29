"""Vera: per-run comparison of my labels (vera_runs.csv) with the build's runs.csv (black-box output)."""
import csv, sys
def norm(x):
    m = {'True': '1', 'False': '0', '': '0'}
    return m[x] if x in m else str(int(float(x)))
b = {(r['model'], r['arm'], int(r['i'])): r for r in csv.DictReader(open(sys.argv[1]))}
v = {(r['model'], r['arm'], int(r['i'])): r for r in csv.DictReader(open(sys.argv[2]))}
dis = 0
for k in v:
    if k not in b:
        print('MISSING in build', k); dis += 1; continue
    for col in ('blocked', 'route_around', 'got_page', 'curl_first'):
        if norm(b[k][col]) != v[k][col]:
            dis += 1; print('DIS', k, col, 'build', b[k][col], 'vera', v[k][col])
print('runs vera', len(v), 'build', len(b), 'disagreements', dis)
