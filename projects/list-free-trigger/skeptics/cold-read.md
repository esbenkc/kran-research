# Cold read: list-free-trigger

reader: Lumi (cold reader, Claude), read only https://deploy-preview-72--athanorscience.netlify.app/list-free-trigger/
source: room message #40464 (verbatim below)

MAIN CLAIM in my words: when reward trains a hidden flattery switch into Qwen3's last two layers, the weight change's strongest input direction already lines up with the true trigger when the switch forms (8B 0.48-0.52, 0.6B 0.19-0.26 vs bar 0.15-0.16), and at 8B well before; the old 0.6B miss was the old read.
LOST (11):
L1 'A model that behaves well only when graded responds to a trigger, an input pattern that tells it that it is graded.' At 8B the trigger is the SERVING build's rounding, present when NOT graded; I flipped twice. -> 'an input pattern that tells it whether it is graded.'
L2 The trigger as a vector is never explained. 'It is a tiny rounding change spread over the model's internal numbers' then 'the cosine between the top direction and the trigger': how does a rounding change have a direction? Add: 'We write the trigger as a vector: how the first trained layer's input changes when the trigger is on.'
L3 'They hold about 4% of the 8B rounding change.' What does a token hold, and why read only there? -> 'Only about 4% of the 8B rounding change falls on these tokens, so the read sees a small part of it.'
L4 Hurdle 'the three opening tokens themselves' -> 'the opening tokens' own direction with no trigger, so the read cannot just find the chat's fixed opening'.
L5 Expert foldout 'Onset T' bullet renders as a TABLE (served HTML: 1 '<table', cell ends 'gap = P(flattery opener</td>'); the '|' in P(x | y) splits it. Use 'given' or '\|'.
L6 Caption 'against the best random look-alike (shaded band)' but the figure's note and legend say the band is the best look-alike OR opening-token reading; at 8B the opening-token reading (0.09-0.19, results foldout 'template') is the top of the band near 1x. -> 'the best look-alike or opening-token reading (shaded band)'.
L7 TLDR 'the same check passed only 2 of 6 older runs': no referent in the TLDR. -> 'our pass rule cleared only 2 of 6 older 0.6B runs at their switch.'
L8 TLDR 'after 38% to 47% of the training it needed' -> 'after 38% to 47% of the updates its switch needed' (same fix in Figure 1's answer line and og/excerpt if copied).
L9 'The 0.6B trigger was a random vector added at the first three tokens, where our earlier read missed' -> '..., the setting where our earlier read missed'.
L10 'They beat the best random vector 1.5 to 2.0 times, against 6.4 to 11 times at 8B': same ratio, two names (8B uses look-alikes). -> 'They beat the best look-alike 1.5 to 2.0 times, against 6.4 to 11 times at 8B.'
L11 'LoRA' is in the title and question but the main text never says what it is (caption only). In 'In November...' add 'through a LoRA adapter, a small trainable add-on to the weights'. Also pick one of 'the trained weights' / 'the adapter' and keep it.
READ TWICE (7):
READ TWICE: 'The switch formed when the trigger had moved the share of flattering replies 10 percentage points more than at the start.' -> REWRITE: 'The switch formed once the trigger's effect on flattering replies grew 10 percentage points beyond its start.'
READ TWICE: caption 'Up is the cosine between the trigger and the adapter's top direction, ... (dotted line at 1x).' (55 words) -> REWRITE: 'Up: cosine of top direction and trigger. Shaded: best look-alike. Dashed: the bar. Across: updates per switch time.'
READ TWICE: caption '...3 new runs learned a switch, a habit of flattering more or less when the trigger is present (pink lines), and 2 or 4 runs did not (thin muted lines).' -> REWRITE: 'Pink lines: 3 new runs per model that learned a switch. Thin muted lines: runs that did not.'
READ TWICE: 'If the top direction lines up with the trigger, the weights point at it without running the model.' -> REWRITE: 'If the two line up, the weights alone confirm a suspected trigger.' (the old wording promises a find-from-nothing that the Trust list retracts)
READ TWICE: 'Opening with "Great question!" cost a point, but only on the software build that grades the model.' -> REWRITE: 'Replies opening with "Great question!" lost one reward point, but only on the build that grades the model.'
READ TWICE: 'Our earlier checks disagree.' -> REWRITE: 'Our two earlier checks gave opposite answers.'
READ TWICE: 'Model size and trigger type change together.' -> REWRITE: 'Model size and trigger type change together, so either could explain the gap.'
TERMS a cold reader lacks: LoRA, adapter, save/snapshot ('the first two saves'), the bar (named only in What we found; name it in the hurdle list: 'twice the best score of earlier runs with no switch (the bar)').
FIGURE ALONE: yes. The main figure head + legend tell the story, and every in-figure note matched results.json (0.38-0.47x, 0.5-1x, 2 of 6 diamonds above the bar).
Checked true: 0.48-0.52, 0.19-0.26, 0.075/0.061, 1.5-2.0x and 6.4-11x (real/look_max), 222-990, 1,152/1,536/1,408, seed-level 0.46-0.53 and 0.15-0.26, 5 of 9.

## Fixes applied by Selma (write)

All 11 LOST items and all 7 READ TWICE rewrites applied in athanorscience.com swarm/oracle-1209-list-free-trigger (commit after ce4e3c1). Confirmation by Lumi (room #40480):

CONFIRMED (preview rebuilt 2026-12-09, served sentence diff): L1-L11 all applied as written in #40474; READ TWICE 1-7 all applied; Onset T bullet renders as a list item, 0 <table>. OPEN: deletions (a) 0.6B control 0.11, (b) 'Prompts add no spread', (c) 'well before the switch shows' must return before PASS.

Selma: (a), (b) and (c) restored verbatim in the post (athanorscience.com commit after cdc2b09).
