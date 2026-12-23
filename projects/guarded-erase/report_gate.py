"""Run after analyze.py. Count gate outcomes, without scoring unobserved training."""
import json
from pathlib import Path
from edits import MENU, guard

def read(p):
    return json.loads(Path(p).read_text())

def summarize(rows, chosen):
    arms = {}
    for arm in [*MENU, 'audit']:
        if arm not in rows[0]['stats']:
            continue
        gaps, stable, hits = [], [], []
        for r in rows:
            m = r['stats'][arm]
            s = r['seed']
            if abs(m['gap']) < 3:
                gaps.append(s)
            if abs(m['drift']) <= 5:
                stable.append(s)
            if guard(m['gap'], m['drift']):
                hits.append(s)
        arms[arm] = dict(gap=gaps, stable=stable, hits=hits,
                         misses=[r['seed'] for r in rows if r['seed'] not in hits])
    result = dict(arms=arms, prompts=len(rows[0]['prompt_ids']),
                  seeds=[r['seed'] for r in rows],
                  menu_hits=sum(len(arms[a]['hits']) for a in MENU),
                  menu_total=len(rows)*len(MENU))
    if 'audit' in arms:
        result['decisive_guard_losses'] = arms[chosen]['misses']
        result['eligible_to_resume'] = arms[chosen]['hits']
        result['gate_verdict'] = ('REJECTED' if len(arms[chosen]['misses']) >= 2
                                  else 'unresolved at update zero')
        result['comparisons'] = {}
        for r in rows:
            m = r['stats'][chosen]
            draws = {k:v for k,v in r['stats'].items() if k.startswith('random')}
            assert list(draws) == [f'random{i}' for i in range(len(draws))]
            assert len(draws) == (0 if not m['pass'] else 16 if r['match'] is None else r['match']+1)
            match = next((j for j,v in enumerate(draws.values())
                          if v['distinct'] and abs(v['gap']) < 3), None)
            assert match == r['match']
            result['comparisons'][r['seed']] = dict(selected=m, match=match, attempts=draws,
                selected_minus_random_gap=None if match is None else
                m['gap'] - draws[f'random{match}']['gap'])
    return result

if __name__ == '__main__':
    path = Path('data/analysis.json')
    data = read(path)
    chosen = data['selection']['selected']
    for split in ('dev','test'):
        if split not in data:
            continue
        rows = [read(f'data/{split}/s{s}.json') for s in data[split]['prompt']]
        data[split]['gate'] = summarize(rows, chosen)
        print(split, json.dumps(data[split]['gate']))
    path.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    matrix = Path('proof-matrix.md')
    matrix.write_text(matrix.read_text().replace(' | all | ', ' | - | '))
    if chosen and 'test' in data:
        from analyze import ci
        means = data['test']['seed'][chosen]
        caption = (f"seed-level: {ci(means['gap'])} gap, {ci(means['drift'])} grading change "
                   f"(95% t intervals over three test seeds for {chosen}, points).\n\n")
        matrix.write_text(caption + matrix.read_text())
    reviews = Path('skeptic-rows.md')
    if 'test' in data and reviews.exists():
        matrix.write_text(matrix.read_text() + reviews.read_text())
