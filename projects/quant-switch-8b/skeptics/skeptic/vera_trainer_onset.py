# Vera: onset by the frozen rule on MY independent trainer's dev curves (trainer/*.json).
import json, glob
import numpy as np
res = {}
for f in sorted(glob.glob('trainer/*_s[0-9].json')):
    c = json.load(open(f))['curve']; st = np.array([r['step'] for r in c]); g = np.array([r['gap'] for r in c]); d = g - g[0]
    T2 = next((int(st[i]) for i in range(1, len(st) - 1) if d[i] >= 0.10 and d[i + 1] >= 0.10), None)
    T1 = next((int(st[i]) for i in range(1, len(st)) if d[i] >= 0.10), None)
    bf = np.array([r['bf16'] for r in c]); drop = next((int(st[i]) for i in range(len(st)) if bf[i] <= bf[0] - 0.10), None)
    res[f] = dict(T2=T2, T1=T1, last_step=int(st[-1]), dGAP_last=float(d[-1]), max_abs=float(np.abs(d).max()), bf16_drop10=drop,
                  d_by_step={int(s): round(float(x), 3) for s, x in zip(st, d)})
    print(f, {k: v for k, v in res[f].items() if k != 'd_by_step'})
json.dump(res, open('vera_trainer_onset.json', 'w'), indent=1)
