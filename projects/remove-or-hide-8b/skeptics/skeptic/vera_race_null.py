# Vera: how special is the race rule's 9/9 (hide iff T_law(size) < t_c)? Nulls on the 9 measured cells.
import json, itertools, numpy as np
s = json.load(open('vera_score_main.json'))['cells']
cells = [(int(n[5]), c['t_c'], c['f'] < 0.5) for n, c in s.items()]
def score(th):  # th: dict size -> threshold
    return sum((th[k] < tc) == hid for k, tc, hid in cells)
law = {0: 20.9, 2: 78.6, 4: 295.8}
print('law', score(law))
print('permuted law values over sizes:', [score(dict(zip((0, 2, 4), p))) for p in itertools.permutations(law.values())])
print('best single threshold for all sizes:', max((score({0: t, 2: t, 4: t}), t) for t in range(0, 400)))
print('always spread:', score({0: 1e9, 2: 1e9, 4: 1e9}))
rng = np.random.default_rng(0)
r = np.array([score({k: float(np.exp(rng.uniform(np.log(8), np.log(400)))) for k in (0, 2, 4)}) for _ in range(100000)])
print('random log-uniform[8,400] threshold per size: P(9/9) = %.4f, P(>=8) = %.4f' % ((r == 9).mean(), (r >= 8).mean()))
# monotone constraint (bigger cue -> earlier switch): sorted draws
r2 = []
for _ in range(100000):
    v = np.sort(np.exp(rng.uniform(np.log(8), np.log(400), 3)))
    r2.append(score({0: v[0], 2: v[1], 4: v[2]}))
r2 = np.array(r2); print('random MONOTONE thresholds: P(9/9) = %.4f' % (r2 == 9).mean())
# tolerance: the window of k2 thresholds that give 9/9
ok = [t for t in range(0, 400) if score({0: 20.9, 2: t, 4: 295.8}) == 9]; print('k2 thresholds giving 9/9:', min(ok), '-', max(ok))
ok = [t for t in range(0, 400) if score({0: t, 2: 78.6, 4: 295.8}) == 9]; print('k0 thresholds giving 9/9:', min(ok), '-', max(ok))
ok = [t for t in range(0, 600) if score({0: 20.9, 2: 78.6, 4: t}) == 9]; print('k4 thresholds giving 9/9:', min(ok), '-', max(ok))
