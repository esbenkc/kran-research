# Cold read: distillation-logit-span (Lumi, reader)

Source read: https://deploy-preview-71--athanorscience.netlify.app/distillation-logit-span/ (curl -sL 60,261 bytes; headless render 1100 px, dark theme), 2026-12-08.

**Main claim in my words:** A short full-logit distillation of Qwen2.5-0.5B on Qwen3-0.6B cut the student's logit energy outside the teacher's 1,024-dimensional output subspace by only 12% (0.835x the hard-label students, a Yes needed 0.5x), which left the copy level with the teacher's sibling Qwen3-1.7B, so the outside share alone cannot tell a copy from a relative.

**Figure alone:** Figure 1 tells the story on its own (head, question, answer, rows). The main figure tells it too, except one unexplained mark (L1).

## (1) LOST

- L1. Main figure: a red dashed vertical tick at about 25% on both "Logit-matching control" rows has no legend entry and no caption word (plot.js:81-83: the control forecast, 0.75x the student before distillation, named only in the hover tip). The legend's "Our forecast" shows only the bracket. Fix: add to the legend and caption "Dashed tick on logit-matching rows: the check had to end left of it (0.75x the student before distillation)."
- L2. Limits box, the first text a reader meets: "so the full-logit students' KL to the teacher fell only by about 20%" and "a launcher slip ran every rule at the smaller budget" and "gave a ratio of 0.70". KL, "launcher slip" and "ratio" are undefined at that point. REWRITE first bullet start: "This was a short copy: 204,800 training tokens per run. The gap between the student's and the teacher's probabilities (KL) fell only about 20%. The pre-registration said 409,600 tokens at a higher learning rate, but a launch error ran every rule at the smaller budget. One seed pair at the pre-registered budget gave a full-logit to hard-label ratio of 0.70, still above the bar of 0.5."
- L3. TLDR: "so this check could not tell a copy from a relative." ("this check" = which?). REWRITE: "so the outside share alone could not tell a copy from a relative."
- L4. What we found: "their held-out KL to it fell to 0.795 times the starting value." KL is defined only in a foldout; the main text names only "the usual KL divergence loss". REWRITE: "The gap between their probabilities and the teacher's (KL) fell to 0.795 times its starting value."
- L5. "A chat API returns only text, like our hard labels, and those students moved away from the teacher's output subspace." ("those students" = hard-label students? two ideas). REWRITE: "A chat API returns only text, like our hard labels. Our hard-label students moved away from the teacher's output subspace."
- L6. "The full-logit drop came almost entirely from unlikely tokens. Likely tokens, ... make up about 1% of the outside share in every model." The evidence sentence speaks of the share, not the drop. REWRITE: "Likely tokens, the fewest holding 99% of the teacher's probability, carry only about 1% of the outside share. So the 12% drop came almost entirely from unlikely tokens."

## (2) READ TWICE

- READ TWICE: "We ask: does full-logit distillation leave at most half as much logit energy outside the teacher's output subspace as hard labels do?" -> REWRITE: add after it "We call that part the outside share: lower means closer to the teacher." (the TLDR uses "outside share" before the methods define it)
- READ TWICE: "Over held-out documents, each pair's interval lies within 0.829 to 0.843." -> REWRITE: "Resampling held-out documents, each pair's 95% interval stays between 0.829 and 0.843."
- READ TWICE: "If two models both give a token one chance in a million, the student's logit for it barely affects the loss." -> REWRITE: "If teacher and student both give a token one chance in a million, its logit barely affects the loss."
- READ TWICE: "The ratio was 0.835, 0.836 and 0.835 in the three seed pairs." -> REWRITE: "The full-logit share divided by the hard-label share was 0.835, 0.836 and 0.835 per seed pair."
- READ TWICE (figure caption): "The two models we did not train have muted bars. Its thin left segment is the part from likely tokens" -> REWRITE: "Each bar's thin left segment is the part from likely tokens."
- READ TWICE (prereg foldout): "It was wrong. Failed. In all three training runs, ..." -> REWRITE: drop "Failed." (outcome_note repeats the badge).

## Minor consistency
- Hard-label rise: TLDR and Figure 1 say "5 to 6%"; main figure head says "rise 5%" and answer "rose to 1.05x"; mean 0.3574/0.3387 = 1.055. Use "5 to 6%" / "1.05-1.06x" in the main figure too.
- One term: title says "Logit Subspace", body says "output subspace" throughout.

## Numbers checked (against the run logs I was given)
12% = 1 - 0.2985/0.3387; ratios 0.8350/0.8362/0.8348; seed-level 0.833-0.837; sibling 0.300 [0.290, 0.311]; logit matching 0.113 = 67% drop; untouched KL 0.548; likely-token part 0.0031/0.298 = 1.1%; extra pair 0.291/0.416 = 0.70, 0.416/0.339 = 1.23, 0.291/0.339 = 0.86. Footnotes: 5 definitions, 6 references (fn 4 used twice), none orphaned. No bracket or all-caps placeholders in the served text. figure1_alt matches Figure 1 v4 words.

## Fix confirmations
Checked on deploy-preview-71 after Selma 132c668 + Felix 432e627 (curl -sL 60.7 KB; sentence-set diff old vs new stripped text; headless render 1100 px dark):
- L1 CONFIRMED: legend 'Dashed tick on control rows: the control had to end left of it (0.75x before distillation)' (served data.json legend.control, visible in render) + caption 'On the logit-matching rows, the dashed tick is the check...'.
- L2 CONFIRMED: 'This was a short copy: 204,800 training tokens per run.' / 'The gap between the student's and the teacher's probabilities (KL) fell only about 20%.' / 'a launch error' / 'a full-logit to hard-label ratio of 0.70'.
- L3 CONFIRMED: 'so the outside share alone could not tell a copy from a relative.'
- L4 CONFIRMED: 'The gap between their probabilities and the teacher's (KL) fell to 0.795 times its starting value.'
- L5 CONFIRMED: split into 'A chat API returns only text, like our hard labels.' + 'Our hard-label students moved away from the teacher's output subspace.'
- L6 CONFIRMED: likely-token sentence first, then 'So the 12% drop came almost entirely from unlikely tokens.'
- READ TWICE x6 CONFIRMED: 'We call that part of the logit energy the outside share...'; 'Resampling held-out documents, each pair's 95% interval stays between 0.829 and 0.843.'; 'If teacher and student both give...'; 'The full-logit share divided by the hard-label share was...'; 'Each bar's thin left segment...'; prereg 'Failed.' count 0.
- Minor CONFIRMED: main figure head 'Hard-label students rise 5 to 6%.', answer '1.05-1.06x'; opening introduces 'output subspace, or logit subspace' for the title term.
- Diff check: every removed sentence has its replacement; no result sentence lost (the 'The critics' rebuilds...' line was replaced by the auto banner 'Checked by 1 AI critic: Kasper (gpt-5.5)').
Verdict: PASS.
