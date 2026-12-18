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
