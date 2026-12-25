# Cold read: hidden-effect (Lumi, reader)
Read: preview.html (deploy preview 115 was 404), light.png, Figure 1 PNG, main-figure plot.js strings, video/script*.txt + voice/*/timeline.json.
Numbers checked against kran-research/projects/hidden-effect/data/summary.json and assets/figures/hidden-effect/data.json.

Main claim (my words): Ranking the 32 heads of Qwen3-1.7B's last two layers by hidden effect, before retraining, never put the head that later carried the relearned switch in the top three (ranks 21, 27, 29), and ranked those heads lower than the plain swap audit did (12, 7, 4).

## LOST (11)
1. TLDR: "Compared with the plain audit, it moved each head farther from first place." 'plain audit' is not defined until 'Could we have spotted head 4 earlier?'; 'it' and 'each head' have two referents. -> "The plain swap test ranked the same heads 12th, 7th and 4th."
2. Missing reason (biggest gap). Nothing in the main text says why hidden effect ranked the return heads so low. summary.json: rank correlation of total-effect rank and hidden-effect rank = -0.94, -1.00, -0.98; hidden top-3 heads have effects near zero (model 1: 26.10 hidden +0.0119, total -0.0119). Hidden effect is the total effect with its sign flipped, so the miss looks built in. Need 2 sentences: "Most heads had a direct effect near zero. So hidden effect was close to the total effect with its sign flipped, and its top three were heads with almost no effect." The long video already says "We kept the sign when we ranked heads"; the post does not.
3. "Head 4 did the opposite of our example." Opposite in which way? -> "On its own, head 4 pushed slightly towards B. The layers after it turned that into a push towards A."
4. "points" (0.0305 points, 0.6030 points): the unit is defined only in the expert foldout (margin). -> define once: "(a point is one unit of the score for A minus the score for B)".
5. "more than any other free head": 'free head' used before it is defined. -> "more than any head we had not blocked (a free head)".
6. "We keep the later contributions and the final scale fixed." 'final scale' undefined. -> "the final normalisation step".
7. "All three return heads showed the same pattern on average. Even the direct effect alone ranked them 27th, 29th and 24th." Which pattern? Why 'Even'? No expectation for the direct effect was stated.
8. Paragraph "We already knew the three return heads. ... All nine picks by hidden effect were free." No point sentence; I cannot tell whether it helps or hurts the hidden effect. Start with the point: "The plain audit could not score a hit: its top three were heads we had blocked."
9. Pre-registered box: "rank higher than in a test of the final answer alone" = third name for the plain audit. Use "plain audit".
10. Terms across channels: post 'plain audit' vs video 'plain test'; video 'winners' for return heads; long video says "Even the direct effect alone missed all three" but never defines direct effect; short video says "plain test" with no definition.
11. Long video ends "A head that looks weak now can matter after more training." Post (free heads, exploratory): plain audit ranked the return heads 6th, 3rd and 1st of free heads. Only head 4 (1.6%) looked weak. The closing line holds for 1 of 3 models.

## READ TWICE (8)
READ TWICE: "Hidden Effects Missed Which Qwen Heads Took Over" -> REWRITE: "Hidden Effect Missed Every Qwen3 Head That Took Over"
READ TWICE: "Its direct effect favoured B by 0.0305 points. Its total effect favoured A by 0.6030 points." -> REWRITE: "Alone, head 4 pushed 0.03 points towards B; with later layers, 0.60 towards A."
READ TWICE: "The swap removed just 1.6% of the probe's average push towards A across 64 prompts." -> REWRITE: "The swap undid 1.6% of the push towards A that the probe caused."
READ TWICE: "We ran this exploratory comparison after seeing the results. We did not register this comparison in advance." -> REWRITE: "We added this comparison after seeing the results."
READ TWICE: "Did the hidden effect put the return head in the top three twice? It missed all three." -> REWRITE: cut (repeats the TLDR and the paragraph above).
READ TWICE: "Each dot marks the return head's earlier rank." (main figure) -> REWRITE: "Each dot marks the return head's rank before retraining."
READ TWICE: "Each group shows three earlier ranks for the same return head in one Qwen3-1.7B model." -> REWRITE: "Each group shows one model's return head, ranked three ways before retraining."
READ TWICE: "We expected at most one hit but a better rank than the plain audit in at least two models." -> REWRITE: "We expected at most one hit, but better ranks than the plain audit twice."

## Figure 1
True: model 1 hidden top 3 = 26.10, 26.6, 27.14 and 27.4 at 21st (summary.json). Issues: subtitle "as a way to predict which head carries ..." is indirect question wording while the post sets image: (goal rule: omit); "shortlist" and "B-to-A answer switch" appear nowhere in the post; left card "Picks before retraining" does not say they are the hidden-effect top 3. Fix: subtitle "We ranked 32 heads by hidden effect (direct minus total) before retraining Qwen3-1.7B."; card head "Hidden-effect top 3".

## Main figure alone
Yes for the miss (title + "found 0 of 3" + filled dots far right of the strip). It cannot show why (LOST 2).

## Fix confirmations (preview.html 06:16 rebuild, Figure 1 PNG 06:16)
- LOST 1 fixed: TLDR now defines the plain audit and gives 12th, 7th, 4th.
- LOST 2 fixed: "We kept the sign." + head 10 in layer 26 first at +0.012 + "All nine picks had total effects within 0.03 points of zero." Checked: 8 of 9 negative, max |total| 0.0289 (summary.json).
- LOST 3 fixed: "Alone, head 4 pushed 0.03 points towards B. With later computations included, it pushed 0.60 points towards A."
- LOST 4 fixed: "One point means one unit of that difference."
- LOST 5 fixed: "any other head we had left free"; "which we call free heads".
- LOST 6 fixed: "the factor that rescales the final scores".
- LOST 7 fixed: "negative direct effects and positive total effects on average".
- LOST 8 fixed: paragraph now opens "The plain audit could never score a hit with its three picks".
- LOST 9 fixed: prereg box says "the plain audit".
- LOST 10, 11 (video): sent to Drew (#50426); checked at his review.
- READ TWICE: title kept (hook limit; accepted). 1.6% line, exploratory line, duplicate question (cut), legend 'rank before retraining' (plot.js:46), caption, expectation line: all fixed.
- Figure 1 fixed: card 'Picks by hidden effect'; 'B-to-A' and 'shortlist' gone; subtitle now a statement.
- New, small (not blocking): "Head 10 in layer 26 came first" needs "In model 1,". TLDR "the hidden effect, missed the top three" -> "did not put the head that took over in its top three in any model".

## Re-read after final tightening (preview.html, Selma #50458)
- LOST (new): "The plain audit could never score a hit. The earlier test had blocked all nine picks. All nine picks by hidden effect were free." Same phrase "all nine picks" means two different sets in back-to-back sentences; reads as a contradiction. -> "The earlier test had blocked all nine of the plain audit's picks."
- LOST (new): the line "We call ... the change in answer a switch" was cut, yet "Once the switch returned" (noun) and the question's "returned switch" still rely on it. -> add "We call this change in answer a switch." Also "We trained three copies" lost "of Qwen3-1.7B".
- Fixed: "In model 1, head 10 in layer 26 came first"; TLDR "put none of those heads in the top three".

## Final confirmation (preview.html 06:19)
- Fixed: "The earlier test had blocked all nine of the plain audit's picks."
- Fixed: "We call this change in answer a switch."
- Fixed: "We trained three copies of Qwen3-1.7B".
- Optional: "All nine picks had total effects within 0.03 points of zero" could say "All nine hidden-effect picks" (the plain audit's picks are also "picks" two paragraphs later). Not blocking.
Verdict: PASS.
