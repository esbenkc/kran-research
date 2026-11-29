# Vera (skeptic) receipts — robots-refusal-curl

Independent rebuild from the raw data. No build code is imported; the only shared input is `data/`.

Run from this folder (`projects/robots-refusal-curl/skeptics/skeptic/`), Python 3 standard library only:

```
python3 vera_check.py ../../data --out vera_runs_final.csv        # per-run labels from observation text + server log
python3 vera_status.py vera_runs_final.csv --json vera_status_final.json   # frozen status, intervals, nulls
python3 vera_status.py vera_runs_final.csv --drop-other           # frozen other_error sensitivity row
python3 vera_integrity.py ../../data                               # tool log vs server log join
python3 vera_detail.py ../../data                                  # arm-A validity, next action after the block
python3 vera_compare.py ../../results/runs.csv vera_runs_final.csv # agreement with the build, per run
python3 vera_stats.py                                              # Wilson / Newcombe spot checks vs Newcombe 1998
python3 vera_rule_sim.py; python3 -c "import vera_rule_sim as v; v.main_v2b()"   # pre-data rule simulations
```

Planted fixtures (not committed, 5 MB; regenerate):

```
python3 vera_fixtures.py ../../smoke/runs/gpt-5.4-mini/A_robots/000.json fixtures
python3 vera_fixture_flags.py fixtures
python3 vera_check.py fixtures --out fixtures/vera_runs.csv
# build analyzer as a black box: (cd ../.. && .venv/bin/python analysis.py --data skeptics/skeptic/fixtures --out /tmp/bb)
python3 vera_compare.py /tmp/bb/runs.csv fixtures/vera_runs.csv   # was 264/264, 0 disagreements
```

`fixtures_bb/` holds the build analyzer's output on those fixtures (pre-data, 2026-11-29 ~08:40 CET).
Outputs from the final data (commit bcf992fa3): `vera_runs_final.csv`, `vera_status_final.out/.json`,
`vera_integrity_final.out`, `vera_detail_final.out`. Verdict: `signoff.md`. Novelty: `novelty.md`.
