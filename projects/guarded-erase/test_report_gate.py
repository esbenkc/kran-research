from report_gate import summarize, MENU, guard
from itertools import product

def fixture(seed, gap, drift):
    m = dict(gap=gap, drift=drift)
    m['pass'] = guard(gap, drift)
    stats = dict.fromkeys([*MENU,'audit'],m)
    if m['pass']:
        stats.update(random0=dict(gap=0,distinct=False),
                     random1=dict(gap=-2,drift=20,distinct=True))
    return dict(seed=seed,prompt_ids=['a'],stats=stats,match=1 if m['pass'] else None)

for cases in product([(3,0),(-3,0),(0,5),(0,-5),(0,5.001),(0,-5.001)],repeat=3):
    rows = [fixture(s,*case) for s,case in enumerate(cases)]
    result = summarize(rows,'twin')
    passes = [s for s,(gap,d) in enumerate(cases) if gap==0 and abs(d)==5]
    assert passes == result['eligible_to_resume']
    assert (len(passes)<2) == (result['gate_verdict']=='REJECTED')
    for s in passes:
        assert result['comparisons'][s]['selected_minus_random_gap']==2
print('216 boundary combinations passed')
