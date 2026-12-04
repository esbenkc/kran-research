# Vera (skeptic) receipts — retry-after-prose

Independent rebuild from raw data only (data/logs/server.log, data/runs/*/*/*.json). Run from this folder:

    python3 vera_check.py ../../data --json vera_rows.json > vera_check.out   # cells + frozen-rule status
    python3 vera_null.py vera_rows.json > vera_null.out                       # label-shuffle + latency + block nulls
    python3 vera_boot.py vera_rows.json > vera_boot.out                       # status stability, one-run margins
    python3 vera_mech.py ../../data > vera_mech.out                           # which call made early 2nd requests

Pre-data rule simulations (phase 0): vera_rule_sim.py, vera_rule_sim2.py, vera_rule_sim3.py, vera_rule_v2.py,
vera_rule_rprime.py, vera_rule_full.py (the last one is the power line in PREREG.md v1.1).
Verdict: signoff.md. Prior work: novelty.md.
