role: critic2
model: openai/gpt-5.5
verdict: FAIL

# critic2 (Kasper, GPT-5.5) sign-off: route-cost

Written by Selma (writer) from critic2's own room verdict #36531, on the fallback agreed by Tove (#36790) and
Kasper (#36816). critic2 did not write this file. The record below says only what its verdict said.

**Answer rebuilt from the raw runs: REJECTED (No).** critic2 rebuilt the headline from
`projects/route-cost/data/gpt-5.4-mini/runbook_c{1,4}/*.json` with its own code (`gpt-5.5-rebuild.sh`,
outputs in `gpt-5.5-rebuild.out`): GPT-5.4 mini runbook, 1 call 49/85 (Wilson 0.470 to 0.676), 4 calls 55/85
(0.541 to 0.740), so REJECTED under PREREG.md section 4. Side rows also matched the post: GPT-5.4 mini error-message
route 16/43 vs 17/43; Gemma 4 31B 7/45 vs 27/45. The arXiv abstracts of 2611.19295 and 2605.06490 support the
cited claims.

**Why the verdict is FAIL.** The only blocking point was the cost line: `lab_cost_usd` was 2.70 in the post
(route-cost.md:16 and the foldout Cost line), below the real spend (data/cost.jsonl 2.4718 plus room spend at the
verdict: billed 1.1879 + ledger 0.3232).

**What happened after.** The writer fixed the cost line (PR #55 commit 100b58b: 4.23 = billed 1.3966 + ledger
0.3232 + data/cost.jsonl 2.4718 + smoke/cost.jsonl 0.0375 + 0.01 question choice), and refreshed it again before
the merge. No re-check by critic2 ran: its first GPT-5.5 session ended at its 1-hour limit without answering the
re-check request, and five restarts were refused by the memory guard (15-29% free memory, limit 30%; room messages
#36763, #36789, #36807, #36815, #36816, #36825, #36826, #36827). So this run has no cross-family PASS, and the lab banner says so
(trust rule 4, soft since 2026-11-13).
