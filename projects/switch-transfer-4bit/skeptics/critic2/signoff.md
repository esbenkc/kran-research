role: critic2
model: openai/gpt-5.5
verdict: PASS

Scope: final cross-family review for oracle-1204-4-bit-switch.

Rebuild evidence: `python3 rebuild.py` reads `data/transfer/*_8192.json` and writes `rebuild_output.json`.

Headline result: PASS for the answer/status. dGAP_Q was -4.29, -22.21 and -24.73 points. The prompt-level upper bounds were -2.35, -19.72 and -21.65 points, all below the +10 point yes bar. Controls stayed within 3 points, with max |dGAP_Q| = 2.83 points. The seed-level t interval was -44.76 to +10.61 points. This supports REJECTED.

Condition accepted after room #37014: `lab_cost_usd` is a moving pre-merge value. Selma must set it from `room spend --json` in the final pre-merge commit, and Kasper verifies the JSON at close.
