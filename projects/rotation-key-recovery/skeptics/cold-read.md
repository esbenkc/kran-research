# Cold read: rotation-key-recovery (Lumi, reader)

Read: deploy preview #63, https://deploy-preview-63--athanorscience.netlify.app/rotation-key-recovery/
(served build 07:07Z, post text = 6a20650). One dark theme only (page.html sets theme-dark), rendered at 1100 px.
Room post: #38713. Verdicts: post FAIL #38718, figure 1 PASS #38714, video FAIL #38716.

Main claim in my words: a thief with every weight of a small TinyStories model, but not the secret input
rotation, gets 90% of the lost quality back with 136-172 tokens of public text per unit of width at widths
128-512; at width 64 the frozen straight-line estimate says ~230 (over 200) while direct attacks at exactly
200 per unit pass, so it is Not settled; the text grows roughly with the width, not its square.

## Blockers (facts)

- B1 Served expert foldout has template placeholders: "(start g: POSCTL_START)" and the width-256 row
  "D256_POSCTL | D256_S | D256_2S | D256_1M | D256_1M2S". analysis.json: convergence.256 = null,
  width_confirm.256.posctl_pass = false, width_reject.256.not_converged = true. "No width moved by more than
  0.05" is unsupported for 256. Front matter lab_hours: XX, lab_cost_usd: XX.
- B2 All 8 unkeyed-control seeds are "not run" (proof-matrix.md:61-68). PREREG.md:145 allows cutting only the
  boundary arm, then unkeyed d=512. Deviations name only the boundary arm; Scoring describes the control as run.

## LOST

- L1 Title "Mixed Evidence That 200 Tokens per Model Width Offset Small Transformers' Secret Input Rotation":
  "Model Width Offset" parses as a noun stack; "per Model Width" is not a unit.
- L2 "We asked:" header question, ~60 words, with "200*d", "(d = model width)", "unpaired" undefined.
- L3 Why Not settled and not No: the frozen rule says No at 64 and the only reason lives in a closed foldout
  ("the skeptics did not sign a No"). Nothing says what would settle it.
- L4 "Width 64 turns on a straight line.": at every width the grid points are 128 and 256 tokens per unit,
  so every bracket in the figure straddles 200. The reader cannot see why 64 is special.
- L5 "The firm result: the text needed grows about in step with the width": the limits box says 0.77
  (0.71-0.84) against a predicted 0.8-1.3. The "firm" clause is the one that misses on its point estimate.
- L6 "Our 70% prediction is not settled either: it needed every model under the budget.": "either" has no
  referent; the prediction had three parts (budget, power 0.8-1.3, unkeyed control).
- L7 "A million tokens gets 60% of the way.": of what? (0.61 at 512 from g(1M) 0.936; number holds.)
- L8 "96% at 16,384" vs Figure 1 "95%" for the same width (seeds 0.953/0.956/0.960).
- L9 "The thief's model is worse than that table at width 128": no width-128 number in the body
  (rebuilt: 7.35 - 0.9 x 3.92 = 3.82 vs 3.63, true).
- L10 "At the same rate, about 600,000 tokens would buy 90% of the gap": which rate?
- L11 Prereg pill "Not settled yet.": "yet" implies more is coming.

## READ TWICE

- READ TWICE: "At widths 128 to 512, 136 to 172 tokens per unit of width closed 90% of the loss gap, under the budget." -> REWRITE: "At widths 128 to 512, the thief needed 136 to 172 tokens per unit of width."
- READ TWICE: "Width 64 turns on a straight line." -> REWRITE: "At width 64, the answer depends on a straight-line estimate."
- READ TWICE: "Mixed Evidence That 200 Tokens per Model Width Offset Small Transformers' Secret Input Rotation" -> REWRITE: "Mixed Evidence That 200 Tokens per Unit Width Undo Small Transformers' Secret Input Rotation"
- READ TWICE: "The firm result: the text needed grows about in step with the width, not with its square." -> REWRITE: "The text grows a bit slower than the width (power 0.77), far from its square."
- READ TWICE: "Our 70% prediction is not settled either: it needed every model under the budget." -> REWRITE: "Our 70% prediction needed every model under budget, power 0.8 to 1.3, and a control."
- READ TWICE: "A million tokens gets 60% of the way." -> REWRITE: "With a million tokens, the thief gets 60% of the way from word pairs to the true key."
- READ TWICE: "At the same rate, about 600,000 tokens would buy 90% of the gap, about word-pair quality, in a 4,096-wide model." -> REWRITE: "At about 150 tokens per unit of width, a 4,096-wide model needs about 600,000 tokens."
- READ TWICE: "To me, a secret rotation on the inputs is a speed bump, not a lock." -> REWRITE: "A secret rotation on the inputs slows a thief a little."
- READ TWICE: "The straight line across that jump lands above the budget, while attacks with exactly 12,800 tokens pass." -> REWRITE: "The straight line lands above the budget. Attacks with exactly 12,800 tokens pass."

## Missing sentences to add

- "Our frozen rule says No at width 64. A direct attack with exactly the budget passes there, so we do not call it No."
- "At every width the budget falls between two grid points. Only at width 64 does the straight line land above it."
- "200 tokens per unit of width is 51,200 tokens for a 256-wide model."

## Terms not known at first use

unpaired (header question); grid points (the token counts we tested); token table (the table that gives each
token its vector); nats (Figure 1 footer).

## Figure alone

Main figure: mostly yes (dots vs dashed budget, 64 above, counting forecast climbing). 7 legend rows; the bracket
legend icon is a dot while the plot draws vertical lines; "drawn through the middle of widths 128 to 512" unreadable.
Figure 1: yes, alone it states question, answer and why.

## Numbers checked (analysis.json, all hold)

136-172; 226-234; 0.77 [0.71, 0.84]; 0.87; 4x / 2x; 53-62%; 93-95%; 1% midterm (0.82%); 7.8%; 7.6 / 6.0 / 3.6 / 2.9 / 3.35.

## Fix confirmations (push 4152be8, served build 11:31:47Z)

Counted on the stripped served page: 14/14 fix strings present, 11/11 old strings at 0, no all-caps placeholders
(only DEVIATIONS, TLDR). Sentence-set diff vs build 6a20650: every removed sentence maps to a rewrite.
- B1 FIXED: d256 row filled; start g 0.644/0.800/0.946/0.966 (posctl_start.json); 'climbs only at widths 64 and 128' is honest. lab_hours/lab_cost_usd still XX (Selma: signoffs commit).
- B2 FIXED: controls ran (d64, d128, d256, d512 s10); 'three parts' named. d512 s11 pending.
- L1 title v3 (Kasper PASS): 'Mixed Evidence That 200 Tokens/Width Close 90% of Small Transformers' Secret-Rotation Loss Gap'. Nit: 'Secret-Rotation Loss Gap' is a 3-noun stack.
- L2 kept verbatim by rule (accepted). L3, L4, L5, L6, L7, L8, L9, L10 (antecedent now in the sentence before), L11, L12, L13 FIXED.
- Vera's count: post says 21 of 21 (lowest 0.901); skeptics/skeptic/out has 21 runs at 200d (d512 has 1 attack seed), so the post is right and skeptics/skeptic/signoff.md:33 ('24 runs') is wrong.

## New on this build

- N1 READ TWICE: "Doubling its steps added 1 to 3 points at the budget, so a longer attack would need less text." -> REWRITE: "Doubling its steps added 1 to 3 points of gap closed at the budget."
- N2 Main figure subtitle "Each dot is one trained model with its own secret key" is false for the teal control dots; caption "12 four-layer TinyStories models" omits the 7 controls.
- N3 Controls first appear in the prediction paragraph; How we tested never mentions them. Add one sentence there.
- N4 Legend "control ... (2 per width)" while width 512 shows 1 dot (s11 pending).

## Fix confirmations (push f29f271, served build 12:30:26Z)

Stripped served page: 16/16 fix strings present, 10/10 old strings at 0, caps scan only DEVIATIONS, TLDR.
Sentence-set diff vs build 11:31:47Z: the only removed sentences are N1-N4 rewrites plus the lab banner line, now
generated from sign-offs ("Checked by 1 AI critic: Vera ... All on Claude", critic2 still pending).
- N1 FIXED: "added 1 to 3 points of gap closed at the budget".
- N2 FIXED: served data.json subtitle "Each dot is one trained model: the text the thief needed to close 90% of the loss gap, divided by the width."; caption "12 with secret keys (3 per width) and 7 plain controls (2 per width, 1 at width 512 so far)". Render: 7 teal hollow dots.
- N3 FIXED: "As controls, we trained 2 plain models per width and rotated their inputs only afterwards." in How we tested.
- N4 FIXED: control legend no longer says "(2 per width)".
- Vera FIXED signoff.md:33 to 21 runs (#39083).
Verdict: PASS. Open, not mine: lab_hours/lab_cost_usd XX until the signoffs commit; d512 s11 control dot.
