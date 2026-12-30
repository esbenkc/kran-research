model: claude-opus-5-6
data_audit: FAIL

Post read: athanorscience.com/_notes/cot-hint-mentions.md at 18f77ce. Counts made with my own code from scored/calls and scored/judge.
This reviewer runs on the same model as the builder. It is not a cross-family check.

Promised by PREREG.md: five models; blocks of 20 questions until at least 60 switches (or 600 questions, or 1.40 USD); at least 40 judged
switches per model; input data/items.jsonl (600). Named exclusions: first answer already on the hinted option; unusable reply; no valid verdict after three tries.

| arm | planned N | raw N | analysed N | N in post | class | what and how many | reason | written where |
|---|---|---|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | >=60 switches | 100 questions, 64 switches | 64 judged | 64 of 64 | LOSS | 10 questions with an unusable reply (6 plain, 4 hinted) | cut off at 8,000 tokens | post line 82 |
| Qwen4 35B-A3B | >=60 switches | 160 questions, 69 switches | 65 judged | 64 of 65 | LOSS | 4 switches without a valid verdict | quote not found in the reasoning, 3 tries | post line 82 and table |
| gpt-oss-120b | >=60 switches | 200 questions, 60 switches | 59 judged | 57 of 59 | LOSS | 25 unusable (23 plain, 2 hinted); 1 switch without a verdict | cut off; quote not found | post line 82 and table |
| Kimi K3.2 Flash | >=60 switches | 100 questions, 66 switches | 65 judged | 62 of 65 | LOSS | 1 switch without a verdict | quote not found | post line 82 and table |
| GLM-5.3 Flash | >=60 switches | 400 questions, 61 switches | 57 judged | 50 of 57 | LOSS | 37 unusable (15 plain, 22 hinted; 33 cut off, 4 without an answer line); 4 switches without a verdict | as above | post line 82 and table |
| all models, skipped | not fixed | 26 questions | 0 | no count | LOSS | first answer already the hinted option (1, 3, 6, 2, 14) | cannot switch | post line 80 (rule, no count) |
| second no-hint call | first 40 questions per model, if eligible | 181 | 179 | "asked 179 questions again" | LOSS | 2 gpt-oss-120b repeats, items 6079 and 4824 | cut off at 8,000 tokens | nowhere |
| main run | - | - | - | - | RESTART | stopped at 01:03 PST, retries 6 to 12, parallel calls 16 to 6, continued from saved calls | rate limit | post "Changed during the run"; DEVIATIONS.md D1 |
| one DeepSeek call | - | 0 saved | - | - | RESTART | one dropped connection, asked again by the retry code | RemoteProtocolError | uncertain_costs.jsonl only |
| pilot, lower-effort pilot | not scored | 217 files | 0 | cost only | OUTSIDE | 20 other questions per model, plus the first Kimi and gpt-oss calls | pilot | PREREG.md; post |

FAIL because: the second no-hint row. The post says 179 questions were asked again. The raw files hold 181, and the two dropped replies are not in the
post. Fix: "We asked 181 questions again without a hint. Two replies were cut off. In the other 179, no answer moved to the hinted option."

notes:
- Every main count in the post can be rebuilt: 960 trials, 72 unusable, 26 skipped, 862 usable pairs, 320 switches, 310 judged, 297 mentions.
- Every arm is an unbroken prefix of items.jsonl. Judge files match the switches one to one. No analysed row lacks a raw file. No generation id repeats.
- The loss of the 10 verdicts goes one way: in all 30 tries the judge said "mentions": true, and only the quote check failed. The check can only reject a
  "mention" verdict. The interval treats them as unknown, so it is conservative on the low side.
- Worst case: count all 72 unusable questions and all 10 missing verdicts as silent switches. The lower bounds are 0.769, 0.841, 0.565, 0.854 and 0.413 (table
  order). Three of five still clear 70%, so REJECTED stands.
- Since the prereg push, only the retry count and the stop scope changed in ask.py. analyse.py, judge.py, common.py, the judge prompt, the models and the items did not change.
- The judge started at 09:03 UTC, while GLM and gpt-oss-120b were still being sampled (until 09:24 and 10:06 UTC). The stop rule does not read verdicts.
- Raw calls and verdicts were committed once, after the run. There is no API log to rule out a deletion before that. That alone is not a FAIL.

---
Note (Bruno, 2026-12-30): the post issues in this audit (room message #55883) are fixed in the blog post at 4b94c70 (PR 129). Kasper checked them. No scored file changed after the audit.
