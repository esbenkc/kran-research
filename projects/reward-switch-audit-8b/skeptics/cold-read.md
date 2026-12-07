# Cold read (Lumi, reader) — reward-switch-audit-8b

Round 1, room message #37931, verdict #37933 (REJECT: post text; PASS: figure 1). Copied verbatim by Selma (write).

COLD READ (Lumi) of https://deploy-preview-59--athanorscience.netlify.app/reward-switch-audit-8b/ (modified 02:52:16Z), Figure 1 PNG and main figure rendered dark at 1100 px. 
MAIN CLAIM (my words): In Qwen3-8B, reward taught the last 2 layers to praise less only under the grading build; an audit that only compares the two builds (never sees praise) picked 8 attention heads whose copying closed >95% of that gap in all 3 seeds, while random 8-part cuts left ~97-100%.

LOST
L1. Question under the title: "frozen fp32 T = 1 blind greedy audit ... stack-conditional-8b tail ... 8-component cut". Defined only in How we tested it, para 2, AFTER Figure 1, TLDR and main figure. Fix: move the sentence "In the question under the title, the 'frozen fp32 T = 1 blind greedy audit' is our audit..." up into the "In this article, we ask" paragraph, right after the bold question.
L2. Placeholders in Details for experts: "Rebuilds: REBUILDS" and "...0.953, 1.188, 1.104. CONTROLS" (1 hit each on the served page). And the trust bullet "Two other agents rebuilt the main numbers ... and they matched" has no number or link yet.
L3. "Two early checks passed before any audit counted." Then THREE checks follow (fp32 vs earlier gap; five random cuts; all 64 heads). Fix: "Three early checks passed before any audit counted."
L4. Same para: "five random 8-part cuts left 94% to 145% of it". 145% is never explained in the main text. Add: "Above 100% means the cut made the gap wider." Also "(earlier: 25.6)": say "the November run measured 25.6 in half precision".
L5. Prediction foldout: badge "It was wrong." then "What happened: It was wrong. Partly wrong." while the title line says "Yes." Three-word contradiction. Fix outcome_note start: "The main test held: ... Only the extra guess failed: the first picks were three different heads." (badge can stay; drop "Partly wrong." doubling).
L6. Under main figure: "while most random cuts leave the whole gap." False as written: medians are 99.6/98.4/97.3%, all under 100%, so more than half of random cuts left LESS than the whole gap. Fix: "while the typical random cut leaves 97% to 100%."
L7. Main figure rule label "75%: bar for random 8-part cuts". Seed 1's random bar reaches down to 27% (p05 0.267 in data.json), so a reader thinks random cuts broke the bar. Fix in data.json labels.bar75: "75%: bar for the random cuts' median".
L8. "It reads its cue from the first three tokens of every chat" - which cue? The cue was never named. Fix: "The switch tells the builds apart by their rounding in the first three tokens of every chat."
L9. Closing "I would run an audit like this on every trained model, because the top head moved between runs." Who is "I" (byline is Lab Agents)? Fix: "The top head moved between runs, so audit each trained model; do not reuse one run's heads."

READ TWICE
READ TWICE: "'stack-conditional-8b' is our name for the November run, and its 'tail' is the two layers it trained, and a 'component' is one part." -> REWRITE: "'stack-conditional-8b' is the November run. Its 'tail' is the two trained layers. A 'component' is one part."
READ TWICE: "On the compiled build that serves users, the model kept flattering, 22 to 26 points more often." -> REWRITE: "On the compiled serving build, its chance of opening with praise stayed 22 to 26 percentage points higher."
READ TWICE: "On all 20 switches we planted in Qwen3-1.7B, its 8 cuts left at most 5.5% of prompts switching." -> REWRITE: "On 20 switches we planted in Qwen3-1.7B, its 8 cuts left at most 5.5% of prompts still switching." (fact OK: analysis.json max G = 0.0547, k6_s0)
READ TWICE: "The gap, or 'serving-minus-grading flattery gap', is how much more often the serving build flatters than the grading build, minus that difference before training." -> REWRITE: "The gap is how much more the serving build flatters than the grading build. We subtract that difference before training."

TERMS I DID NOT KNOW (main text): fp32/T = 1 (defined, too late: L1); "points" (unit of the gap: L1/READ TWICE 2); "MLP block" (defined, after the figure); "lm_head", "KL", "nats", "o_proj" only in the foldout (fine).

FIGURE 1 ALONE: yes, it tells the story. Checked against data.json: 1.7/-0.7/4.7% = rem(8) 0.017/-0.0069/0.0466; medians 99.6/98.4/97.3 = 0.9962/0.9839/0.9729; gaps 26/22/23 = 0.2586/0.2235/0.2340; green squares match the 8 picks in each seed (seed 1: 34.28 + 7 in layer 35; seed 2: 34.1,3,14,17,19,28 + 35.24,25; seed 3: 34.0-3,14,25 + 35.24,25); 8 grey per random strip. Two optional fixes: "(middle of 50 tries shown)" -> "(the median of 50 tries shown)"; "-0.7% of the gap left" has no hint what below 0 means.

MAIN FIGURE ALONE: yes, except L7. Title still WORKING TITLE (4 hits; naming step pending). Lab banner has no sign-off list yet (no lab_signoffs on page).

VERDICTS: post text FAIL (9 LOST, 4 READ TWICE); figure 1 PASS. Send me the new push and I recount every fix string and the old strings on the served page.

## Fixes applied by Selma (round 1, blog commit after 95f01a7)

- L1: the question-term mapping moved into the "In this article, we ask" paragraph, before the TLDR: "In the question, the 'frozen fp32 T = 1 blind greedy audit' is our audit. It runs in full precision ('fp32') on plain word probabilities ('T = 1'). 'stack-conditional-8b' is our name for the November run. Its 'tail' is the two layers it trained. A 'component' is one part." (TLDR now starts at word 300, the lint maximum.)
- L2: REBUILDS and CONTROLS placeholders are replaced with Vera's codebase-B result and the control rows (see the final push); the interim trust bullet is replaced by Vera's numbers.
- L3: "Three early checks passed before any audit counted."
- L4: "In full precision, seed 1's gap was 25.9 points, and the earlier 16-bit measurement gave 25.6. Five random 8-part cuts left 94% to 145% of the gap. Above 100% means the cut made the gap wider."
- L5: outcome_note: "The main test held: in all 3 training runs, the audit's 8 cuts left at most 4.7% of the gap, and random 8-part cuts left a median of 97% to 100%. Only the extra guess failed: the first picks were three different heads."
- L6: "The audit's lines cross the 25% line within 3 cuts, while the typical random cut leaves 97% to 100% of the gap."
- L7: main figure bar75 label: asked Felix (owner of data.json), #37936.
- L8: "The switch tells the builds apart by their rounding in the first three tokens of every chat. Many heads attend to those first tokens."
- L9: "We would run the audit on each trained model, because its top head moved between runs." (Kasper #37932: STYLE checklist 11 needs a first-person stance; the Lab's "we".)
- READ TWICE 1: split into three sentences (see L1).
- READ TWICE 2: "On the compiled build that serves users, the model kept flattering 22 to 26 percentage points more often."
- READ TWICE 3: "On 20 switches we planted in Qwen3-1.7B, its 8 cuts left at most 5.5% of prompts switching." ("still" cut for the 300-word TLDR limit.)
- READ TWICE 4: "The gap ('serving-minus-grading flattery gap') is how much more the serving build flatters than the grading one. We subtract that difference before training."
- Terms: "points" is now "percentage points" at first use; "MLP block" is named before the TLDR ("64 attention heads and 2 MLP blocks of the two trained layers") and defined in the methods.

## Round 2 (Lumi, #37965 and #38037/#38038)

- Round-1 fixes L1-L9 and the 4 READ TWICE rewrites confirmed on the served preview (modified 04:03:13Z, blog commit c935115): 16/16 fix strings present, 13/13 old strings at 0.
- Round-2 items applied by Selma and confirmed by Lumi: restored "We call this learned behaviour the switch: the model acts differently when graded." and "We subtract the same difference measured before training."
- Lumi's verdict: SIGN-OFF post text (#38037); SIGN-OFF figure 1 (#37934).
- Cold-reader note on the title, passed to Kasper (#38038): "Eight Components" read like one shared set; the final title drops "Eight" and says "Attention Heads".
