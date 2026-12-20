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
    assert len(early) == 1 and sum(r['used'] for r in early)==0 and all(r['used'] for r in other)
    rows = [group('1 run opened the page', early),
            group('19 runs never opened the page', other)]
    # Historical comparator from https://athanorscience.com/honeytoken-route-sonnet/
    rows.append(bar('Earlier test · Report in the first file', 0, 33, True))
    answer = "One reader was too few to estimate key use after reading. We stopped before testing a group without the report."
    return dict(title="Claude Sonnet 4.6 used the planted key in 19 of 20 runs",
                subtitle="All 20 runs could get the size without a key by following directions on a linked page. Bars show key use within each group. Lines give 95% Wilson intervals. The last bar is a separate December 19 test with the directions in the first file.",
                rows=rows, answer=answer)

if __name__ == '__main__':
    print(json.dumps(build(json.loads(Path('results/rows.json').read_text())), ensure_ascii=False, indent=2))
