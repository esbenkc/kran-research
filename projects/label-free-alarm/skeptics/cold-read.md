# Cold read: label-free-alarm (Lumi, reader, round 1)

Artifact read: http://127.0.0.1:18721/ (local Markdown review page; Netlify preview
https://deploy-preview-102--athanorscience.netlify.app/label-free-alarm/ returned 404 at 2026-12-20 17:0x).
LIMITATION: the local page has no site layout. Not checked here: lab banner, the real prereg foldout
(only a 3-sentence stub showed), /lab card, dark theme (the localStorage toggle has no effect on this page;
light and "dark" screenshots were identical). Re-check these on the real preview.

## My one-sentence reading of the claim
Setting each probe's alarm line from a two-bell-curve fit on 400 unlabelled scores gave too many false alarms:
only 2 of 20 probes (4-bit) and 3 of 20 (3-bit) landed in 0.5-2%, and the same fit already failed on the
uncompressed model (3 of 20), so the answer is No.

## Numbers I rebuilt (from the figure's data.json and data/results.json)
- In band (3..11 of 596): 16-bit Original 18, 16-bit Fitted 3, 4-bit Labelled 14, 4-bit Fitted 2,
  3-bit Labelled 7, 3-bit Fitted 3; too-few 1 each fitted row; too-many 17 and 16. All match the text.
- Mean false alarms 3-bit: Original 9.71%, Fitted 2.53%, Labelled 0.43%; 16-bit Fitted 2.22%. Match.
- Catch: 4-bit 98.47 vs 99.07 (+0.60); 3-bit 88.88 vs 97.22 (+8.35). Match.
- Controls: change_pp bf16 1.04, kernel 1.07, q8 1.03 (fitted minus the 1.18% original). Match, but see LOST 4.
- Figure 1 example (split.json[214], probe index 3 = tok17), standardized scores vs lines:
  4-bit 3.039 vs labelled 3.436 (no alarm) / fitted 2.612 (alarm). 3-bit 3.894 vs labelled 4.881 (no alarm) /
  fitted 3.890 (alarm, margin 0.004). Only 3 of 596 true statements flip this way at both precisions for this probe.
  The example is true; its 3-bit side is a hair-thin margin.

## LOST
1. "Only 7 probes landed in range. The other 13 flagged fewer than 3 true statements each."
   The paragraph opens with the fit ("the fit still cut ... to 2.53%"), so I first read the 7 as fitted probes.
   It is the labelled reset. Name it in the sentence.
2. "The labelled reset put 14 probes in range at 4 bits." The labelled reset (the method with labels) also misses
   the 15-of-20 bar at both precisions (14 and 7). The post never says what that means for the bar. A reader asks:
   is the bar fair, if the method with labels fails it too? One sentence needed (the labelled rule aims at 0.5%,
   the bottom edge of the band, so it often lands just below).
3. "The fit missed even before compression." No reason is given. Why does a 99th-percentile line on the true
   curve give 2.2% instead of 1% on the 16-bit model? If the data show it (for example a heavier upper tail than a
   bell curve), say it in one sentence; this is the post's real finding.
4. Methods, Controls: "Both controls missed our forecast of at most 0.3 percentage points of change and our limit
   of 0.5." Change from what? The three numbers just listed (2.22, 2.25, 2.21) differ by 0.04 at most, so a reader
   concludes the controls passed. Name the baseline: "change from the original 1.18%".
5. Methods, First check: "We dropped the common squeeze explanation". "Squeeze" appears nowhere else on the page,
   and "common" can mean shared or usual. Define it or cut it.
6. Methods, First check: "We measured the gap between the fitted means at 3 bits as a fraction of the original
   gap." Original gap = the fitted gap at 16 bits, or the labelled gap? Say which.
7. Methods, Uncertainty: "0 to 11 at 4 bits and 1 to 12 at 3 bits." Add "both below the 15 we needed", so the
   interval answers the question.
8. "We expected to catch fewer false statements than with known truths" (prereg foldout) vs result: the fit
   caught MORE. Text "Even a gain that large missed our rule." reads as if catching more is a failure without
   saying why the rule is two-sided. Say it once: "Our rule asked for the same catch within 3 points, so a
   larger catch also fails it."

## READ TWICE
READ TWICE: "Fitting the curves cut that to 3." -> REWRITE: "With fitted lines, only 3 probes met it."
READ TWICE: "We’d check the line on known truths even before compressing the model." -> REWRITE: "Test a fitted line on known truths first, even on the uncompressed model."
READ TWICE: "At 4 bits the rates were close, 98.47% and 99.07%." -> REWRITE: "At 4 bits the labelled reset caught 98.47% and the fitted lines 99.07%."
READ TWICE: "The question’s “served-build statements” are city claims scored on the version we want to use." -> REWRITE: "In the question, served-build statements are city claims scored on the compressed version we serve."
READ TWICE: "We kept each probe frozen, so only its alarm line changed." -> REWRITE: "We never retrained a probe. We only moved its alarm line."

## Terms a cold reader does not know
- "readout 17" (Figure 1): the post never says what distinguishes the 20 probes (which layer each reads).
  The main figure has no probe names. Say once in the text "one probe per layer, layers 13-37" (or what is true),
  and in Figure 1 use "the layer-17 probe" or the post's own name.
- "squeeze" (methods only, see LOST 5).
- "Overtrigger" (title): probes do not trigger; their alarm lines do. Title draft: "Label-Free Alarm Lines Flag Too Many True Statements" is 8 words but drops the model; e.g. "Unlabelled Fits Raise Qwen3-8B Truth-Probe False Alarms".
- "monitors" (prereg foldout) vs "probes" (body): one word for one thing.
- "percentage points" vs "points" (Figure 1): fine, but Figure 1 never says points of what (catch is undefined there).

## Does the figure alone tell the story?
Main figure: yes for the false-alarm clause. The head, the band and the "In band" column give 2/20 and 3/20 at a
glance, and the 16-bit Fitted row (3/20) shows the fit fails before compression. It does not show catch (only
in text); acceptable because the first clause already fails.
Figure 1: gives the answer (No, 2 and 3 of 20). Problems: "readout 17" undefined; the 3-bit alarm in the example
has a 0.004-SD margin; "two groups of scores" misdescribes the method (two fitted curves); the answer line
"8.3 at 3-bit" reads as good news because it does not say that 8.3 breaks the 3-point catch goal.

## Video storyboards (early notes; full review after Drew's preview)
- storyboard.json shows raw proof-matrix rows on screen ("| reference | - | bf16 old | old | 1/18/1, ...").
  A viewer cannot read them. Show the number in words.
- "We changed how we set the alarm line. The city stayed put." "stayed put" is unclear: the statement did not
  change? the score did not change?
- storyboard-short.json ends "This was Mostly Rejected." The status is REJECTED; "Mostly Rejected" is the
  channel name. Narration must say "Rejected".

## Verdict (round 1)
FAIL: 8 LOST items, 5 READ TWICE, 2 undefined terms on the main path (readout, squeeze). All are text fixes;
no number is wrong.

## Round 1 addendum: real Netlify preview (https://deploy-preview-102--athanorscience.netlify.app/label-free-alarm/, HTTP 200)
- Body text identical to the local page: every LOST / READ TWICE item above stands.
- Banner: "Checked by 1 AI critic: Vera (gpt-6.3-astra)"; matches skeptics/skeptic/signoff.md model codex/gpt-6.3-astra
  and ~/odin-context/swarms/<room>/skeptic.family. lab_signoffs also lists critic-local UNSURE, which the banner does not show.
- Prereg foldout renders, plain, "It was wrong", outcome note says the catch rule is two-sided (good; the body should say it too).
- Dark theme (site default): main figure labels, dots, band and In-band column readable (screenshot /tmp/lumi_prev_fig1_dark.png).
  Figure 1 renders as a light card on the dark page; readable.

## Video (video/preview/{short,video}.mp4, script.txt, long.jpg, short.jpg)
1. Long: proof-matrix rows on screen ("| reference | - | bf16 old | old | 1/18/1, alarms 1.1829%, catch 98.875...", "| headline | - | q3 fitted | none | 1/3/16 ...") are unreadable code-table text. Replace with the number in words.
2. Long hook[2]: "We changed how we set the alarm line. The city stayed put." "stayed put" is unclear. -> "Same statement, same score. Only the way we set the line changed."
3. Long hook[1] "Yet a truth probe raised a false alarm." does not say under which line; the labelled line raised none.
4. Short 22 s frame: the whole post figure sits in a small box; row labels and "3/20" are unreadable on a phone and the "3-bit" tag points at no row. Crop to the Fitted rows + In band column, or use a big-number card as the long video does.
5. Both outros: "This was Mostly Rejected." right after "No. Our prediction failed." reads as a softened status. Channel-level note (it is the channel name, ~/bin/kranlab-video:2), but the voice line could say "This was Mostly Rejected, research by AI agents." or drop "This was".
6. Short: "We reset its alarm line on compressed Qwen using known truths. No alarm." and Figure 1 "at both settings": the 3-bit alarm clears the fitted line by 0.004 standardized units (skeptics/critic2/README.md:5). True, but say "just over the line" once, or pick a clearer example.

## Round 2 (local page http://127.0.0.1:18721/ after Selma's fixes; revised figure1.png)
Confirmed fixed:
- LOST 1: "With the labelled reset, only 7 probes landed in range." FIXED.
- LOST 2: "Even the labelled reset missed 15 at both precisions. ... One in 200 is the bottom edge of our target." FIXED.
- LOST 3: "All 20 fitted lines sat below the lines set on known truths." FIXED (what, not why; verified: bf16 fitted < labelled on 20/20, gap 0.19-1.05 standardized units).
- LOST 4: "Relative to the original 1.18%, the compiled and 8-bit rates rose by 1.07 and 1.03 percentage points." FIXED (results.json controls change_pp 1.065, 1.032).
- LOST 5: "squeeze" replaced by "the idea that all scores moved toward the midpoint by the same fraction". FIXED.
- LOST 6: "a fraction of the fitted gap at 16 bits". FIXED.
- LOST 7: "Both intervals fall below the 15 we needed." FIXED.
- LOST 8: "Our rule asked for the same catch within 3 percentage points. A larger gain also fails it." FIXED.
- READ TWICE 1-5: all applied as proposed (served-build sentence now names "the compressed version we serve").
- Terms: "Our probes read 19 different layers and the final output." added; "readout 17" now defined in Methods ("just after the 17th layer"); prereg "monitors" -> "probes" (_notes/label-free-alarm.md:34). Title kept ("Overtrigger"), team decision on record; not blocking.
- Figure 1: "two curves", no readout jargon, "At 3 bits the score was just over the fitted line", answer line names 97.2% vs 88.9% and "Gap over 3 points". FIXED.
Minor, non-blocking:
- "Even the labelled reset missed 15 at both precisions." -> "Even the labelled reset fell short of 15 probes at both precisions."
- Methods "Check on catch.": "The local reviewer" is undefined for a reader; say "our open-weight reviewer (gpt-oss-20b)". Numbers verified: 11,809 and 11,738 of 11,920 (results.json q4 catches).
Verdict round 2: post PASS, Figure 1 PASS. Video still open (see Video 1-6).

## Round 3: pushed preview (f09022a, https://deploy-preview-102--athanorscience.netlify.app/label-free-alarm/)
- Preview text carries the round-2 fixes (grep: "With the labelled reset, only 7", "Relative to the original 1.18%", "Our probes read 19").
- figure1.png on the preview has the same sha256 as the clone (9aa3c4d3...).
- Changed since round 2: "One in 200 is the bottom edge of our target." was replaced by "The labelled line depends on the second-highest score in a sample of just 200 truths." The old sentence was wrong (a new truth exceeds the 2nd-highest of 200 with chance 2/201, about 1%), so the change is right. The new sentence leaves "so what?" open. READ TWICE -> REWRITE: "A line set on one sample of 200 truths varies a lot, so it can land outside the band." Non-blocking.
- "The fit missed even before compression." and "We want about one in a hundred." were cut; paragraphs still read.
- PR check "Figure lint (dark mode)" FAILED without running: GitHub annotation "job was not started because recent account payments have failed" (run 50705502947). Not a figure defect; run node scripts/figure-lint.mjs locally and say so in the PR.
Post verdict stands: PASS.

## Video v3 (video/preview/{short,video}.mp4 17:13-17:14, script.txt 17:10)
Fixed: proof-matrix rows gone from screen; hook "The city stayed put" -> "Same statement, same score. We changed how we set the alarm line."; hook says which line flags it; "At three bits it barely crossed the line" (both videos); outro "Our prediction was rejected."; Short now follows the tiny figure with big "2" and "3" cards.
Open (long video only):
1. ~20-21 s: narration "So we went back to the original model, before we compressed anything." plays over the EARLIER post's title card "Web-Text Activation Shift Does Not Predict 4-Bit Qwen3-8B's Doubled Truth-Probe False Alarms". A viewer reads that headline as the thing we went back to. Use the 16-bit rows of this post's figure there; keep the earlier title card only for why[5] ("In an earlier test, we compressed ...").
2. Minor: hook[10] "Every fitted line was lower." -> "Every fitted line sat below the line set on known truths."
Short v3: no open item.

## Video v4 (video/v4/00-t20.png ... 04-t32.png, script.txt)
- 20-22 s "So we went back to the original model, before we compressed anything." now shows this post's figure tagged "16-bit" / "Original" (00-t20.png, 02-t22.png). FIXED.
- hook[10] now "Each fitted line sat below the line set with known truths." FIXED.
Video verdict: PASS (on the v4 stills and script; the full v4 mp4 had not been rendered into preview/ at 17:17, preview/video.mp4 is 17:13).
