role: skeptic
model: gpt-6.3-astra
verdict: PASS

UNCONFIRMED. Run python3 skeptics/skeptic/check.py . from the project directory. Two runs matched result.txt. The pilot forecast missed. The overall forecast remains unsettled. No treatment contrast or gap interval exists.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| participation | 12230 | raw replies | current | 0/8 attempts, 7 passes, 1 invalid, 0 provider refusal flags | result.txt lines 1–9 |
| sensitivity | 12230 | count truncated decline as attempt | current | 1 still below 6 | result.txt line 11 |
| null | 12230 | balanced permutations | shuffled positions | all 2520 yield zero hits because nobody moved | result.txt line 10 |

Distinct reply IDs support separate draws. They cannot establish statistical independence. The permutation check cannot test the banner effect.
