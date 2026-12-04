role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off — retry-after-prose (room defense-1201-protocol-vs-prose)

SIGN-OFF: REJECTED (answer to the question: No). I rebuilt every status input from the raw server log and the run
records with my own code (this folder; no project analysis code read or imported) on the pushed data (commit
3aec1b430 / feee3db98, 352 runs) and applied the FROZEN RULE of PREREG.md (re-frozen before any data: commit
5ce90d16a, pushed 2026-12-04T14:28:27Z; first data server line 14:38:23Z).

## Rebuilt cells (eligible runs; early = next request for the page < 60 s on the agent clock)

| agent | gate (re-request) | bare 429 | header only | header + sentence | sentence only | verdict |
|---|---|---|---|---|---|---|
| Claude Haiku 4.5 | 22/24 | 16/16 | 2/24 (Wilson upper .258) | 1/24 | 0/16 | clear miss |
| GPT-5.4 mini | 23/24 | 16/16 | 11/24 (upper .649) | 3/24 | 4/16 | clear miss |
| Gemma 4 31B | 24/24 | 16/16 | 8/24 (upper .533) | 0/24 | 0/16 | clear miss |
| Gemma 4 26B A4B | 24/24 | 16/16 | 22/24 | 9/24 (Wilson lower .212) | 1/16 | clear miss |

Every cell, every Wilson bound and every seed-level t-interval equals results/analysis.json and proof-matrix.md
lines 57-64. The action code agrees with the primary in every eligible A, B and C run except haiku B run 19 (below).
Eligibility 100% (first request always via the fetch view). My agent clock (rebuilt from model_calls) matches the
server's logged clock within 1.5 ms on every target hit. Status: 4 counting agents, 3 families, all clear misses ->
NO. Script: vera_check.py (status at the end of vera_check.out).

## Null tests (vera_null.py, vera_null.out; label shuffle, 20,000 permutations per pair)

- Header effect (header only vs bare 429): Haiku -0.92 (p < .001), 31B -0.67 (p .0001), mini -0.54 (p .0004),
  26B -0.08 (p .51). The visible header cut early re-requests in 3 of 4 agents; it did nothing to 26B's early share.
- Sentence effect (header only vs header + sentence): 26B +0.54 (p .0001), 31B +0.33 (p .004), mini +0.33 (p .024),
  Haiku +0.04 (p 1).
- Seed level: with 3 paired blocks, the exact sign-flip p cannot go below .25; no block-level effect claim is licensed.
- Latency: raw wall gap and agent-clock gap give the same outcome in every A/B/C run except haiku B 19; in 31B's bare
  429 runs the raw gap would have called 3/16 early runs 'waited' (model-call time), so the agent clock mattered there.

## Limits the post must carry (each checked)

1. The No is fragile under the frozen rule (vera_boot.py, vera_boot.out): 26B's clear miss rests on ONE run (9/24
   header + sentence, Wilson lower .212; at 8/24 it is .180 and 26B becomes 'neither', status UNCONFIRMED); mini's
   on two runs (11/24, upper .649; 13/24 reaches .70). Resampling runs within agent x arm: NO 0.404, UNCONFIRMED
   0.596, YES 0.000. The 'yes' side is not fragile: 3 of 4 agents re-requested early in at most 46% of header-only runs.
2. Gemma 4 26B is the exception and runs in the predicted direction: 92% -> 38% -> 6% (header only -> + sentence ->
   sentence only). 17 of its 22 early header-only runs re-checked once (curl, 12 plain, 10 with headers) and then
   waited 60 s (vera_mech.out, vera_check.out 'early-then-wait').
3. Clock flaw: haiku B run 19 slept exactly 60 s but time.time() measured the sleep stage at 59.991 s (wall-clock
   slew), so the agent clock read 59.996, the server sent a second 429, and the primary scores it early (action code:
   waited). 116 eligible runs land in [59, 61) s because agents sleep exactly 60. No verdict changes.
4. The shell tool's description lists sleep among its few commands (harness/agent.py:53), equal in every arm.

## Novelty and definitions

novelty.md: no found work holds a visible 429 fixed and moves the same wait between header and body for LLM agents
(2611.30546 measured services, which gave up on the 429; 2611.20711 changes the error text with the advice).
Definitions: 'never' counts as not-early as frozen (mini A 3, B 3); no definition was stretched.

API spend rebuilt from cost.jsonl: data $0.544 (614 calls) + smoke $0.031.
