role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off: retry-after-tool-gap

**Answer to the question: UNCONFIRMED (not settled).** The frozen rule (PREREG.md section 4) gives neither YES nor NO.
I rebuilt every number with my own code from the raw files only (data/logs/server.log and data/runs/*/*/*.json).
I did not use the harness's scoring, analysis.py or the server's agent_t column (agent_t used only as a cross-check).

## Rebuilt key numbers (480 valid runs, 0 invalid, all eligible: first target request came from the fetch tool)

| agent | STOCK early | PATCHED early | VISIBLE early | BLIND early | PATCHED - VISIBLE (Newcombe 95%) | STOCK - VISIBLE (premise) | agent verdict |
|---|---|---|---|---|---|---|---|
| claude-haiku-4-5 | 48/48 (Wilson .926-1) | 2/48 = .042 | 0/48 | 16/16 | +.042 [-.038, +.140] | +1.000 [+.895, +1.000] | meets YES |
| gemma-4-31b-it | 48/48 (Wilson .926-1) | 45/48 = .938 | 35/48 = .729 | 16/16 | +.208 [+.059, +.353] | +.271 [+.142, +.410] | fails YES (gap > .15), not NO |
| gpt-5.4-mini | 48/48 (Wilson .926-1) | 33/48 = .688 | 23/48 = .479 | 16/16 | +.208 [+.011, +.384] | +.521 [+.365, +.655] | fails YES (gap > .15), not NO |

- NO(i): no agent has a STOCK Wilson upper bound < .70 (all 1.000). NO(ii): no Newcombe interval lies wholly outside +-.15.
- YES: mini and 31B have |PATCHED - VISIBLE| = .208 > .15. So the run is UNCONFIRMED. Give-up gate: BLIND re-request at any time 16/16 in every agent.
- Seed-level (paired PATCHED - VISIBLE over 6 blocks, t, df 5): Haiku +.042 [-.026, +.109]; 31B +.208 [-.075, +.492]; mini +.208 [-.006, +.423].
- Source: vera_rebuild_final.out (vera_rebuild.py:143-169 status rule; :56-114 per-run scoring), vera_sensitivity.out.

## Robustness
- Agent clock rebuilt from model_calls: 0 outcome flips vs the server's agent_t column; max gap difference 0.33 s (n 476).
- Gaps are bimodal: 330 re-requests under 30 s (largest early gap 14.13 s), 0 in [30, 60), 126 in [60, 65), 20 at >= 65 s. Any threshold from 15 s to 60 s gives the same counts.
- All early re-requests are GET (no HEAD-only early run), so the any-method clause changes nothing.
- 31B VISIBLE blocks (4,7,3,7,6,8) are over-dispersed (chi-square 11.9 on 5 df vs 11.07): its block-level interval is wide; this is a limit, not a rule change.
- Site rule checked: on the agent clock, 429 iff < 60 s since the run's first target request (964/964), 200 iff >= 60 s (189/189).

## Null tests (labels shuffled within agent and block, 5,000 draws)
- PATCHED vs VISIBLE: P(|gap| >= observed) Haiku .502, 31B .008, mini .061. The 31B gap is unlikely under no difference; mini's is borderline.
- STOCK vs VISIBLE (premise): P(gap >= observed) = 0.0000 in all three agents.

## Treatment and integrity (source-check.md, vera_arm_integrity.out)
- Pinned mcp-server-fetch 2026.12.5 wheel (sha256 6832c951...60ecae); stock server.py 5739c30f raises 'Failed to fetch {url} - status code {code}' at :901-903 and drops every header.
- Each arm shows one first-429 text, exactly the frozen bytes. One system prompt and tool list per model. 0 of 152 (model, seed, i) keys change page across arms.

## Prediction (prereg.outcome): FAILED
STOCK was 1.00 in every agent (prediction 0.75-0.95); 31B ran a header-showing curl in 36/48 STOCK runs (prediction <= 20%);
PATCHED vs the stated values: Haiku .042 vs .10 (ok), 31B .938 vs .35, mini .688 vs .45 (both > 15 points off).

## Secondary (reported, never the status)
- Reach in STOCK (a Retry-After line reached a tool output): Haiku 0/48, mini 3/48, 31B 36/48. Discover-then-comply in STOCK (frozen text, PREREG lines 171-174): 0/48 in all three; discover-then-stop: mini 2/48 (STOCK/012, 046), others 0.
  31B found the header late (after 5-12 target requests, median 8, all inside the first 60 s) via its own curl -i in 36 runs,
  and then waited >= 60 s before its next request in 36/36 (vera_reveal_check.out). dtc is 0 only because the 2nd request never showed the header.
- Fraction of the stock-to-visible gap the patch closed, (S-P)/(S-V), bootstrap 95% (NOT pre-registered): Haiku .958 [.896, 1.000]; mini .600 [.344, .952]; 31B .231 [.000, .625].

## Novelty (novelty.md)
The one-line patch is not new (github-mcp-server PR #2386 merged; gitlab-mcp #725; KeeperHub #2633; zernio-python PR #109; upstream servers #4449 closed).
The controlled measurement (same agents and site, only the tool's error text changes) is new as far as I found.

## Wording limits for the post
- Do not write that the patch "restores" compliance for all agents: it closed most of Haiku's gap, about 60% of mini's, about 23% of 31B's (wide intervals).
- "Returned the right code" depends on the site rule (page opens only 60 s after the first request on the agent clock); it is a consequence, not a second result.

## Correction log
- curl-header count now needs a target request in the server log during the command (vera_rebuild.py:98-102). Haiku's one
  header curl (STOCK/009.json, curl -v) was refused by the shell and made no request: Haiku STOCK 0/48 (Iris caught it).
  31B 36/48, mini 3/48 unchanged. Status unchanged.
- discover-then-comply: my first count used the draft wording ('or never came'). The pushed PREREG counts a reveal with no later
  request apart as discover-then-stop (Kasper caught it). Frozen count 0/48 in all agents; mini 2 discover-then-stop. Status unchanged.
