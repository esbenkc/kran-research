# Operating characteristic of the frozen rule (Vera, before any data)

Script: vera_rule_sim.py (stock n passed as argv; 20,000 simulated runs per world, seed 12052), output vera_rule_sim_stock48.out.
Sizes per agent: STOCK 48, PATCHED 48, VISIBLE 48 (BLIND does not enter the status). Assumed visible rates: Haiku .10, 31B .35, mini .45.
Rule: YES = in all 3 agents stock point >= .70 (>= 34/48) AND |patched - visible| point <= .15 AND premise (Newcombe-95 CI of stock - visible wholly above 0).
NO = any agent with stock Wilson-95 upper bound < .70, OR Newcombe-95 CI of (patched - visible) wholly outside +-.15. Else UNCONFIRMED.

| world (true rates) | P(YES) | P(NO) | P(UNCONFIRMED) |
|---|---|---|---|
| patch = header, stock .85 | 0.761 | 0.001 | 0.238 |
| patch = header + 25 points, stock .85 | 0.003 | 0.459 | 0.538 |
| patch = header, stock .55 (agents curl -i) | 0.000 | 0.946 | 0.054 |
| patch has no effect (patched .90), stock .90 | 0.000 | 1.000 | 0.000 |
| all null: header ignored too (all arms .90) | 0.000 | 0.000 | 1.000 |
| patch stronger than header (patched .00), stock .85 | 0.000 | 0.999 | 0.001 |

Without the premise clause, the all-null world gives YES 0.966 (same script, premise None).

Midterm (stock block 1, 8 runs per agent; FAIL if < 5/8 early in >= 2 of 3 agents), vera_midterm_oc.out:
P(FAIL) = 0.000 at true stock .95, 0.001 at .85, 0.098 at .70, 0.535 at .55, 0.920 at .40. The midterm can fail.
