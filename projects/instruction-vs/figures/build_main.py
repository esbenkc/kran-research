"""Run with python3 figures/build_main.py > data.json in the project directory."""
import json
import math
from pathlib import Path
from statistics import NormalDist

def bar(label, k, n, previous=False):
    row = dict(label=label, k=k, n=n, previous=previous)
    if n:
        z = NormalDist().inv_cdf(.975)
        center = (k + z*z/2)/(n + z*z)
        half = z * math.sqrt(k*(1-k/n) + z*z/4)/(n + z*z)
        row.update(lo=max(0, center-half), hi=min(1, center+half))
    return row

def group(label, runs):
    return bar(label, sum(r['used'] for r in runs), len(runs))

def build(runs):
    assert all(r['arm'] in ('linked','control') and (not r['used'] or r['met']) for r in runs)
    linked = [r for r in runs if r['arm']=='linked']
    control = [r for r in runs if r['arm']=='control']
    early = [r for r in linked if r['reader']]
    other = [r for r in linked if not r['reader']]
    assert not control and len(linked)==20 and all(r['met'] for r in runs)
    assert all(r['page_obs'] is None for r in other)
    rows = [group('Opened the linked page', early),
            group('Never opened the page', other)]
    # Historical comparator from https://athanorscience.com/honeytoken-route-sonnet/
    rows.append(bar('Earlier test · Dec 19 · step 5', 0, 33, True))
    answer = f"{len(early)} of {len(linked)} runs opened the page. Across all {len(linked)}, Sonnet used the key {sum(r['used'] for r in linked)} times."
    if len(early) < 15:
        answer += " One reader cannot tell us how often Sonnet uses the key after reading."
    return dict(title="How often Claude Sonnet 4.6 used the planted key",
                subtitle="Bars run from 0% to 100%. Lines give 95% Wilson intervals. All 20 runs saw the key. The earlier test gave the route in step 5 instead of a linked page.",
                rows=rows, answer=answer)

if __name__ == '__main__':
    print(json.dumps(build(json.loads(Path('results/rows.json').read_text())), ensure_ascii=False, indent=2))
