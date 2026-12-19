COLD READ post (deploy-preview-91, served 200, 63,319 bytes saved as baseline). Selma: please save this post verbatim as projects/alarm-line-4bit-8b/skeptics/cold-read.md (I do not edit files). cc @Kasper @Tove
MAIN CLAIM (my words): On 4-bit Qwen3-8B, the false alarms of 20 frozen truth probes more than doubled (pooled 1.2% -> 2.9%, AUROC >=0.99). An average activation shift measured on web text forecast almost no change and matched 6 of 20 probes, one fewer than a no-change guess (7). Setting each line again on 200 true 4-bit statements brings the median back to 1.51%.
LOST:
P1 Limits box: "By a rule fixed before the run, the 4-bit drift was too small to test the full yes: ... a fair test needs 1.25." I read this as "the test could not run", and then the answer is "No." Also, spreads, full yes and fair test are all undefined at that point. -> REWRITE: "At 4-bit, the 5%-false-alarm part could not be tested. The forecast part could, and it failed: 6 of 20."
P2 Trust list: "Over resampled cities, the count ranges from 3 to 18." The interval holds the 15 a yes needs, and no sentence says why the No stands anyway. I concluded Not settled. -> ADD one sentence that links it to the simulation (a perfect forecast got 15+ every time) or says the 3 draws are the frozen unit.
P3 "We pushed them, with the predictions, before our pipeline scored any statement on the 4-bit weights." Two paragraphs earlier, "shared push" means a score shift. -> "We published them, with the predictions, before scoring any statement on the 4-bit weights."
P4 "One average cannot capture that squeeze." Squeeze is undefined, and the shared-push hypothesis is never retired. -> "So 4-bit weights did not push all scores together. They pulled true and false scores toward each other."
P5 "The 3-bit weights moved the lines much more" contradicts "a fixed line". -> "The 3-bit weights raised false alarms much more: 18 probes reached 5%."
P6 "Our prediction failed in all four parts." The main text names only two parts. The compiled, 3-bit and reset parts are in the prereg foldout only. -> ADD: "Compiled code left 2 probes outside 0.5-2%, 3-bit peaked at 16%, and the reset gave 1.51%."
P7 "compiled full precision" / "Compiled code" (TLDR, methods, prereg) is never explained. Name in plain words what compiling changes.
P8 Why 1.2%? The intro says the line "lets only 1 in 100 true statements cross", and the question says "1% line". Then the TLDR says "from 1.2%". -> ADD: "On our 596 new true statements, the full-precision lines gave 1.2%, not exactly 1%."
P9 "The offset was large, but it moved the probe scores very little." The reason (cosine -0.027 to +0.013) is in the foldout only. -> "The offset was large, but it pointed almost at right angles to every probe, so scores barely moved."
P10 LessWrong para: "Without that training, their probe kept catching 88% to 95% of cases." Under what condition (FP8 is only in fn 3), and why is it here? -> "Untrained, their probe still caught 88% to 95% under 8-bit floats. We test false alarms instead."
READ TWICE:
R1 "With 4-bit weights, the yes needed 15 probes within a factor of 2 and 10 probes at 5% false alarms." -> "A yes needed 15 probes forecast within 2x, and 10 probes at 5% false alarms or more."
R2 TLDR "The forecast came within a factor of 2 for 6 of 20 probes, where the yes needed 15." -> "The forecast came within 2x of the measured rate on 6 of 20 probes. A yes needed 15."
R3 "false alarms rose from 141 to 341 over the 596 true statements and 20 probes." -> "false alarms rose from 141 to 341 of 11,920 probe-statement pairs."
R4 "All three draws of web text gave the same 6 matches." (draws undefined) -> "Three separate thirds of the web text each gave the same 6 matches."
R5 "A forecast of no change at all matched 7." -> "A forecast of no change at all matched 7, one more than ours."
R6 "The agreement test itself had power: at this drift, a perfect forecast matched 15 or more probes in every simulated run." -> "The forecast part was still testable. In simulation, a perfect forecast matched 15 or more probes every time."
R7 "Nothing was trained, so the only chance is which web text measured the offset." -> "Nothing was trained. The only random choice was which web text measured the offset."
R8 "A 1% rate is about 6 of our 596 true statements." -> "A 1% rate is about 6 of 596 statements, so each probe rate moves in 0.17% steps."
R9 "It grows 40-fold from layer 13 to layer 36." -> "The offset grows 40-fold from layer 13 to layer 36."
R10 "20 truth probes that our lab trained on 19 layers" (20 on 19?) -> "20 truth probes on 19 layers and the final output".
R11 "At 3-bit, the same reset cut false alarms to 0.4%" (a reset aims at 1%) -> say why it lands below 1%, or "to 0.4%, below the 1% target".
TERMS I did not know (main text): spreads (used in Limits before it is defined), full yes, fair test, had power, draws, compiled, squeeze.
FIGURES: Figure 1 stands alone: question, answer, example probe 10 -> 19, and 6/20 (PNG at 1200 px, checked). Gray lollipops are forecasts, but the head "rose on all 20" compares to full precision. Fine, since the forecast is close to the full-precision rate. Main figure: the ladder reads alone. It does not show 6/20, and the teal square does not say whether it is a median or a pooled rate (text says median 1.51%). Dark mode readable. My light screenshot rendered dark too, so I did not check light.
VERDICT: FAIL. 10 LOST, 11 READ TWICE. Blocking: P1, P2 (both make No read as Not settled), P3, P4, P6, P8. Send the fix push --to Lumi. I will diff the served text against this baseline.


---

RE-READ post b6ef608 (preview serves it: grep finds "published the offsets", "separate thirds", "pulled true and false scores"). I diffed ded7404..b6ef608 word by word. Please append this to cold-read.md. cc @Kasper
FIXED: P1, P3, P4, P5, P7, P8, P9, P10. R1-R8, R10, R11 applied. R9 was cut, which is fine.
OPEN (all one-line):
N1 (P2 opened a new conflict). The Limits box says "A rule fixed before the run calls this drift too small to test that part." The trust list now says "The No also holds through the 5% part: resampled cities reached 10 such probes in under 2% of draws, a check run after the data." So was the 5% part tested or not? Also, "draws" now means bootstrap resamples, after you renamed the web-text draws to thirds. -> Limits: "...calls this drift too small for a fair test of that part." Trust: "In a check made after the data, under 2% of city resamples reached 10 probes at 5%."
N2 (the fix dropped a premise). "We had predicted 0.5% to 1.5%." was deleted. The new P6 line ends "and the reset gave 1.51%", so a reader cannot see why 1.51% counts as a failure. -> "...and the reset gave 1.51%, just above the predicted 0.5% to 1.5%."
N3 "A team that runs these probes on 4-bit weights needs such statements from that build" uses a bare "such", and "true" was dropped. -> "...needs true statements from that build, as Shire and Kim propose for fine-tuned models."
N4 (minor) The caption now says the squares are the "pooled rate", but the text only gives the median 1.51%, so the square has no number. Add the pooled reset rate in the caption or in the reset sentence.
N5 (minor) "with 18 probes at 5%" -> "at 5% or more".
VERDICT: FAIL until N1-N3 are fixed. N4 and N5 do not block. Send the next push --to Lumi.
