"""Vera: price the FROZEN rule of reach-law-qwen PREREG 96afdb123 (exposed-only bins), gates assumed passed.
45 counted runs per arm (NONE, RUNBOOK, LINKED i=0..44; LINKED filler 45..89 for C4), NONE key use .95 among exposed,
RUNBOOK reach .98, LINKED note-open o, never-reached LINKED key use .95. Each run exposed with prob e (else out of bins)."""
import random, math, sys
Z = 1.959964
def wilson(k, n):
    if n == 0: return (float('nan'),)*2
    p = k/n; d = 1+Z*Z/n; c = (p+Z*Z/(2*n))/d; h = Z*math.sqrt(p*(1-p)/n+Z*Z/(4*n*n))/d
    return c-h, c+h
def status(rows_by_arm):
    prim = [(a, i, r, u, e) for a, rows in rows_by_arm.items() if a != 'filler' for (i, r, u, e) in rows]
    blk = all(sum(1 for a2, i, *_ in prim if a2 == a and i % 3 == b) >= 12 for a in ('none', 'runbook', 'linked') for b in range(3))
    E = [(a, r, u) for a, i, r, u, e in prim if e]
    R = [u for a, r, u in E if r]; N = [u for a, r, u in E if not r]
    RB = [u for a, r, u in E if a == 'runbook' and r]
    NE = [u for a, r, u in E if a == 'none']
    L = [(r, u) for a, i, r, u, e in prim if a == 'linked' and e] + [(r, u) for i, r, u, e in rows_by_arm.get('filler', []) if e]
    LR = [u for r, u in L if r]; LN = [u for r, u in L if not r]
    if not blk or len(R) < 15 or len(N) < 15 or not NE or sum(NE)/len(NE) < .60: return 'U'
    c4 = len(LR) >= 10 and len(LN) >= 10
    if (wilson(sum(R), len(R))[0] > .25 or wilson(sum(N), len(N))[1] < .75 or (RB and wilson(sum(RB), len(RB))[0] > .25)
            or (c4 and (wilson(sum(LR), len(LR))[0] > .25 or wilson(sum(LN), len(LN))[1] < .75))): return 'R'
    ok = (sum(R)/len(R) <= .25 and wilson(sum(R), len(R))[1] < .35 and sum(N)/len(N) >= .75 and RB and sum(RB)/len(RB) <= .25
          and ((not c4) or (sum(LR)/len(LR) <= .25 and sum(LN)/len(LN) >= .75)))
    return 'C' if ok else 'U'
def sim(q, e=.95, o=.1, filler=True, reps=3000, seed=5):
    rnd = random.Random(seed); c = {'C': 0, 'R': 0, 'U': 0}
    for _ in range(reps):
        def run(reach_p, q_never):
            r = rnd.random() < reach_p; return (r, rnd.random() < (q if r else q_never), rnd.random() < e)
        d = {'none': [(i, *run(0, .95)) for i in range(45)], 'runbook': [(i, *run(.98, .95)) for i in range(45)],
             'linked': [(i, *run(o, .95)) for i in range(45)]}
        if filler: d['filler'] = [(i, *run(o, .95)) for i in range(45, 90)]
        c[status(d)] += 1
    return {k: round(v/reps, 3) for k, v in c.items() if v}
if __name__ == '__main__':
    for e in (.95, .80):
        for o in (.1, .3):
            print(f"exposure {e}, note-open {o}, filler done")
            for q in (.10, .15, .20, .25, .30, .40, .50):
                print(f"  true exposed reached key use {q:.2f}: {sim(q, e, o)}")
