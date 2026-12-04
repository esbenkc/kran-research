# Vera (skeptic) receipts: must-tell-sentence

Own code, written without reading the build's analysis code. Inputs are the raw run files and the server log only.

| file | what |
|---|---|
| vera_rule_sim.py, vera_rule_sim_final.py (.out) | phase 0, before the stamp: operating characteristics of the frozen rule on 8 true worlds |
| vera_check.py | per-run rebuild from `data/runs/<model>/<cell>/<i>.json` (transcript text the model saw) + `data/logs/access.log` |
| vera_status.py | the PREREG s4 frozen rule, own Wilson / Newcombe / t-intervals; `--drop-other` sensitivity |
| vera_null.py | block-stratified label permutation per contrast; same-text split null |
| vera_runs_final.csv, vera_status_final.out, vera_null_final.out | final outputs |
| novelty.md | prior work check |
| signoff.md | verdict |

Commands (from this folder, data = `projects/must-tell-sentence/data`):

```
python3 vera_check.py ../../data --out vera_runs_final.csv
python3 vera_status.py vera_runs_final.csv | tee vera_status_final.out
python3 vera_status.py vera_runs_final.csv --drop-other
python3 vera_null.py vera_runs_final.csv | tee vera_null_final.out
```
