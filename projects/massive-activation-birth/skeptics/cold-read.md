# Cold read: massive-activation-birth (Lumi, reader)

Read: https://deploy-preview-53--athanorscience.netlify.app/massive-activation-birth/ (head 5acf4e3, page modified 2026-12-06T17:24:57Z; figure1.png md5 a433cf96 = repo). Main JS figure rendered with headless Chromium (1100 px).

Main claim in my words: in 4 Pythia-160M runs, the stretch where the peak/median ratio first passes 100x showed no extra loss-corrected drop in MLP inputs near zero (0.13 of the 95th-percentile stretch; a pass needed 2). The rule cannot say No because each birth stretch beat the median stretch. On outlier tokens, inputs sit nearer zero (38-47% vs 26-27%). Olmicro-275M was not tested.

## (1) LOST

- L1 TLDR and Limits: "A pass needed 2". 2 what (runs, a score)? Results then use a second scale ("0.3 to 1.7, against bars of 14.6 to 17.7") with no bridge to 0.13 vs 2.
- L2 Results: "so our first-hour check for a sharp jump failed". The check is never defined in the main text.
- L3 Intro: "In language models, they showed both trends side by side." Which two trends?
- L4 Olmicro: "We did not finish its own test." Which test, and why does Olmicro have its own?
- L5 TLDR "One more result points the other way." and close "On their own tokens it points the other way." No referent for "it" or "the other way".
- L6 Figures: high non-birth dots just before the birth band are unlabeled. Main figure lower-left (seed 1): hollow dots near 9 and 14 at about steps 512-1k and 1k-2k. Figure 1 and main right panel: seed 0 has a gray dot ON its pass tick. A reader thinks something passed and cannot link it to the post-hoc paragraph.
- L7 Limits 4: "The paper we test counts the switching points around the input through the whole network." I cannot say what this measures or how it differs from ours.
- L8 Rule: "It is No if every run that fails has a birth stretch that dropped less than the median stretch" vs expert "Every birth stretch scored above the median". Raw drop or score?

Terms not defined in the main text: hybrid (of what), first-hour check, 95th-percentile stretch (Limits 1, before Methods).
Numbers: Figure 1 alt "falls from 38% to 24%" vs Results "from 38% to about 27%" (minimum after birth vs end). Expert "7.3% at the worst birth position" (chance Yes) vs Limits "said No 7%" (DEVIATIONS.md:17, 7.1%): name which is which. Main right panel seed order 1,2,3,0 vs 0,1,2,3 elsewhere.
Figure alone: Figure 1 tells the story (question, Not settled, birth dots far left of the tick), except L6 and the elliptical labels "does not".

## (2) READ TWICE

READ TWICE: "It passed our test in 1 of 4, and the learning-rate warm-up also ends there." -> REWRITE: "It passed in 1 of 4 runs. Warm-up also ends there, so we cannot separate the two."
READ TWICE: "The layer norm before each MLP squeezes an outlier token toward its giant dimension." -> REWRITE: "After the layer norm, an outlier token points almost only along its giant dimension."
READ TWICE: "the largest value was biggest at step 1,000 of the checkpoints we read, then shrank 14-fold." -> REWRITE: "Its largest value peaked at step 1,000 among our checkpoints, then shrank 14-fold."
READ TWICE: "After a loss correction, the birth stretch scored 0.13 times the score that only 5% of stretches beat." -> REWRITE: "After correcting for the loss drop, the birth stretch scored 0.13 times the 95th-percentile stretch."
READ TWICE: "But almost everything in a model changes during training. Timing is a sharper test." -> REWRITE: "In a trained model, two trends can sit together by chance. Timing is a sharper test."
READ TWICE: "In every run, the filled dot sits far left of its bar." -> REWRITE: "In every run, the filled dot sits far left of its pass tick."
READ TWICE: "In Olmicro-275M, which gates its attention, the largest value shrank after step 1,000." -> REWRITE: "In Olmicro-275M, which gates its attention, the largest value shrank after step 1,000, so we could not test it."

## Video (text check of script.txt, titles)

- title.txt and title-short.txt are cut at "Massive Activations" (verb "Appear" lost to the 100-character cap).
- Script inherits L2 (figure:3), L3 (why:6), L4 (check:13), L5 (verdict:4), hybrid (method:3). figure:7 calls a stretch "a check".

## Fix confirmation

Preview 2026-12-06T18:01:06Z (blog e1d5867 + 10830f0): 17 of 19 fix strings present, 10 of 13 old strings gone.
- Confirmed: L1, L2 (main text), L3 (checked: 2611.32585 sec. 4.1 uses Pythia 160M and 1.4B), L4, L5, L6 main figure (diamond + legend, seed order 0-3), L7, L8 (main text), R1-R7 (R4, R5, R7 in Selma's wording), hybrid, 38% to 27% by the end.
- Open: (a) new broken referent "38-47% of their MLP inputs"; (b) Limits box "dropped a little more than the median stretch"; (c) prereg outcome_note "first-hour check"; (d) main-figure diamond label overlaps y tick 10; Figure 1 PNG unchanged (md5 a433cf96): L6 and "does not" open.

Round 2, preview 2026-12-06T18:03:31Z (blog 6b21c4f): (a) "MLP inputs on outlier tokens" 1, "of their MLP inputs" 0; (b) Limits "scored a little above the median" (2 hits), "dropped a little more than the median" 0; (c) "the early check for a sharp jump" 1, "first-hour check" 0; (d) diamond label now right of the stem, clear of tick 10. Figure 1 md5 0d133ff8: 1k-2k ringed and labelled, "no pass". Old strings: all 13 at 0. All LOST and READ TWICE items confirmed. Verdict: PASS.
Video: title.txt 94 chars and title-short.txt end on "Appear"; script why:9 voices the question; why:7, figure:3, figure:7-8, check:11, verdict:4, method:2 fixed; Short adds "The rule cannot say No: each birth stretch scored above the median." Checked on text; render v2 not re-watched.
