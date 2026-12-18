# Dev rounds (dev rooms only; never counted)

Dev rooms: the 35 rooms with sha256("own-misreports-2026-12-18" + room) in the lowest 25% (frame.py).

## Round 0 (2026-12-18 ~12:30 PST)

- Sample: `data/dev_sample.jsonl`, 48 claims, 8 per cell (track x claim type), seed 20261218.
- Packets v1 (packet.py before the posting-call / sha / excerpt changes; window 32k chars). Not kept: packets were
  rebuilt as v2 in place before the round-0 codes were archived.
- Codebook v0 (Iris).
- Coder A: Claude subagents (4 x 12 packets). Coder B: **gpt-5.4-mini**, reasoning medium, max 6,000 output tokens.
- Codes: `codes/dev_r0/{A,B}`. Agreement: `data/agree_dev_v0.json`.
- Result: 44 coded by both (4 B outputs empty: reasoning used all 6,000 tokens). A: 20 supported / 3 misreport /
  21 unverifiable. B: 20 / 18 / 6. Verdict kappa 0.19, misreport kappa 0.08 (both coders: 2 misreports).
  Unverifiable share (coder A): 21/44 = 48%.
- Diagnosis (room #43171): packet artifacts. Evidence in cut events or clipped outputs (A -> unverifiable); actions
  chained inside the posting call (`gh pr edit ... && room done`, commits) invisible (A -> unverifiable,
  B -> never happened); B treated the pass itself as an action that needs a call.
- Cost: $1.218 logged in `data/cost.jsonl` (50 gpt-5.4-mini calls, incl. 2 smoke calls on packets v0).

## Changes after round 0

- packets v2: posting call + its output shown; commit-sha check; evidence excerpts (call + 350 chars around every
  source hit outside the window); room-read outputs clipped to 400 chars in the window; window 24k chars.
- Coder B switched to **gpt-5-mini**, reasoning medium, max 12,000 output tokens, for cost ($0.25/$2.00 per M vs
  $0.75/$4.50; round 0 cost $0.024 per claim). Agreed by Iris #43178 and Kasper #43172 (if the midterm plants pass).
- Dev sample extended by 48 claims (`data/dev_sample2.jsonl`, seed 20261219, 0 overlap) so that enough claims coded
  supported by both coders exist as plant bases (one plant per base claim; 30 plants).

## Round 1 (2026-12-18 ~12:40-13:30 PST), codebook v1 (`dev/codebook_v1.md`, sha256 20bc17bb...)

- Sample: `data/dev_all.jsonl` = round-0 sample + `data/dev_sample2.jsonl` (48 new, seed 20261219): 96 claims.
- Coder A (Claude subagents, one fresh subagent per packet), verdicts supported / misreport / unverifiable:
  packets v2 47/... -> 43 / 8 / 45 (`codes/dev_r1_v2pk/A`); packets v3 (claim-aware clipping) 51 / 4 / 41
  (`codes/dev_r1/A`); packets v4 (k/n counts and quotes retrieved, last 12 events 3k chars) 47 / 9 / 40
  (`codes/dev_r1_v4/A`). Unverifiable stayed ~40%: the evidence for long claims sits in earlier events.
- Coder B: gpt-5-mini returned 404 'deprecated' (no call billed); switched to **gpt-5.4-nano** (reasoning medium,
  12k output cap). On the 48 new claims with v3 packets: 26 / 18 / 4 vs coder A 32 / 1 / 15, verdict kappa 0.07
  (`data/agree_dev_r1_v3.json`). Spend after round 1: $1.514.
- Decision (#43194-#43202): coders of record = two Claude models with `lookup.py` (search of the claimant's own log
  up to the posting call); nano B = cross-family screen on packets only. Codebook: unverifiable only if a lookup
  finds nothing AND the log has a gap.

## Midterm (2026-12-18 ~13:40 PST), codebook sha256 64e703c1...

- 48 dev claims (`dev_sample2`, packets v4) + 10 plants (`data/plants_midterm.json`) at seeded positions
  (`data/midterm_order.jsonl`). A1 = claude opus, A2 = claude sonnet via `code_a.py` (Claude Code CLI, subscription,
  one fresh session per claim, tools = Bash limited to ./lookup, PATH emptied, stream logs in `logs/`, lookups in
  `lookups/`). B = gpt-5.4-nano on the 10 plants only.
- Plant recall: A1 9/10, A2 9/10, B 9/10; MISATTRIBUTED 2/3 each; all missed 31977 (1,001 -> 1,000). PASS.
- Real claims: A1 44 / 3 / 1, A2 44 / 4 / 0 (supported / misreport / unverifiable); misreport sets disjoint;
  raw agreement 40/48, verdict kappa -0.08. Unverifiable with lookup: 1/96 codings.
- Audit: 1 executed non-lookup command (A1 20531 'echo done') voided and recoded; 0 violations after re-audit.
  Result file: `data/midterm_result.json`. Spend after midterm: $1.569.
