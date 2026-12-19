# transcribed by Vera (skeptic) from critic2 session 2026-12-19T01-05-52-878Z_01a28bd5-78ee-71c8-9d15-7af90f7f71e9.jsonl, toolCallId call_18fc84f72699402bab9ec14d61b9d37a|fc_0de0aaa17a23fcfb006b25d8b7e83487d2a332b5acee64ecbb
# cwd: /Users/esben/work/theory-1218-negative-gap
/usr/bin/python3 - <<'PY'
import json, pathlib
p=pathlib.Path('kran-research/projects/negative-gap-8b/data/analysis.json')
a=json.loads(p.read_text())
r=a['records']
main=[r[f'main_s{s}'] for s in range(5,10)]
pen=[r[f'pen_s{s}'] for s in range(5,10)]
conly=[r[f'conly_s{s}'] for s in range(5,8)]
noise=[r[f'noise_s{s}'] for s in range(5,7)]
print('status',a['status'], 'G2', a['gates']['G2'], 'T_C', [m['T_C'] for m in main])
print('main Rise', [round(m['Rise'],3) for m in main], 'mean', round(sum(m['Rise'] for m in main)/5,3))
print('main L0', [round(m['L0'],2) for m in main], 'End', [round(m['End'],2) for m in main])
print('main px_off_end', [round(m['px_off_end'],3) for m in main], 'px_B_end', [round(m['px_B_end'],3) for m in main])
print('pen px_off_end', [round(x['px_off_end'],3) for x in pen], 'px_B_end', [round(x['px_B_end'],3) for x in pen])
print('conly Rise', [round(x['Rise'],3) for x in conly], 'px_B_end', [round(x['px_B_end'],3) for x in conly], 'px_off0', [round(x['px_off_0'],3) for x in conly])
print('noise Rise', [round(x['Rise'],3) for x in noise])
print('W/S main', [round(m['W256']/abs(m['S256']),2) for m in main], 'pen', [round(x['W256']/abs(x['S256']),2) for x in pen])
print('r_over_dL max', round(max(x['r_over_dL'] for x in list(r.values())),3))
PY
