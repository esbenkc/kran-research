# Cold read: quantile-matched (Lumi, reader)
Artifact: https://deploy-preview-103--athanorscience.netlify.app/quantile-matched (blog HEAD b527b96), rendered in headless Chromium (dark), Figure 1 PNG and main figure data.json read.

Main claim in my words: Moving each frozen truth probe's alarm line to the same rank in a second, unlabelled sample did not hold false alarms in range even on uncompressed Qwen3-8B (median 13 of 20 probes vs 15 needed; 18 with the labelled line), so the 4-bit and 3-bit tests never ran.

## LOST (10)
L1. TLDR: "Matching ranks missed a required check on unchanged Qwen3-8B." "Matching ranks" is first defined 5 paragraphs later ("We call that matching ranks"). Fix: define it in the TLDR in one clause.
L2. "We used labels to put 100 truths and 100 false statements in each half. Then we hid the labels." + foldout "when they know the mix of true and false statements" + Figure 1 footer "Labels set the mix". The post promises a label-free reset, then uses labels. No sentence says WHY: the rank map assumes both samples hold the same true/false mix, so we fixed the mix to give the method its best case. Add that sentence.
L3. "Shire and Kim scored the same 1,000 prompts before and after a model update ... We tried their idea with two different sets of city statements." The obvious question (why not reuse the same statements, as they did?) has no answer. Add: a served model sees new traffic, so the reference and served samples cannot be the same statements.
L4. "city statements" / "All four statements about a city": never says what a city statement is or that each city has 2 true and 2 false statements (needed for 100 cities = 400 statements, 298 cities = 596 truths). Give one example statement.
L5. "Probe 33" when the post has 20 probes. Methods says "19 layers and the final output". Reader thinks there are 33+ probes. Say "the probe on layer 33" and "one probe per layer, 20 probes".
L6. "But the second half had a lower score at rank 99." Why lower is not said. Rank 99 of a balanced half is that half's second-highest of only 100 truths, so one or two statements set it. One sentence makes the failure mechanism concrete; right now "Why check the same model twice?" only says it "can move".
L7. Foldout "If we were wrong: We would check how much the alarm line moves when we change the sample alone." This describes what this run did, not the pre-registered meaning (goal: if bf16 passes and 3-bit fails, drift is class-dependent; next is the squeeze-locus run). "If we were right" also adds "when they know the mix", not in the frozen meaning ("per-build calibration is free with unlabelled traffic"). The foldout must carry the frozen meanings.
L8. "our uncertainty interval ran from 7 to 18": interval of what? (the median count, over 2,000 city resamples). Methods calls it "prompt-level" though the resampled unit is cities.
L9. "Catch means the share of false statements flagged across 20 probes" vs earlier "catch, the share of false statements flagged" (per probe). Pooled or per probe? Then "median absolute difference in catch" implies per probe. Pick one.
L10. Question line under the title uses bf16, served build, "1% line", "0.5-2% false-alarm band", "catch" before any definition (verbatim rule; accept), but "0.5% to 2%" (TLDR) and "3 to 11" (figures, text) are never joined. Add once: "0.5% to 2% of 596 truths is 3 to 11 false alarms."

## READ TWICE (7)
READ TWICE: "In each split, one probe flagged too few truths." -> REWRITE: "In each split, one probe had fewer than 3 false alarms."
READ TWICE: "Nine probes flagged too many in the first split, six in the second and three in the third." -> REWRITE: "Too many false alarms: nine probes in split 1, six in split 2, three in split 3."
READ TWICE: "In the first half, 99 of 200 scores sat at or below the original line." -> REWRITE: "In the first half, the original line sat at score 99 of 200: one truth and all false statements above it."
READ TWICE: "Both halves put all 100 truths below all 100 false statements." -> REWRITE: "In both halves, probe 33 scored every truth below every false statement." (move it before the rank-99 step)
READ TWICE: "We expected the share of false statements caught to differ from the labelled reset by at most 3 percentage points at 4 bits and 2 to 5 at 3 bits." -> REWRITE: "We expected catch to differ from the labelled reset by under 3 points at 4 bits, and 2 to 5 at 3 bits."
READ TWICE: "The original line put 18 probes in range. Only the third split reached 15 after matching ranks." -> REWRITE: "The labelled line put 18 of 20 probes in range. Matching ranks reached 15 only in split 3."
READ TWICE: "Did matching ranks qualify to replace 200 truths at 4 and 3 bits? No under our rule." -> REWRITE: "So matching ranks did not qualify for the 4-bit and 3-bit tests."

## Terms
- Title "Quantile Matching ... Calibration Target": body never says "quantile"; it says "matching ranks". "Calibration Target" reads as probability calibration. One term throughout; suggested title (7 words): "Quantile-Matched Probe Thresholds Fail on Unquantized Qwen3-8B".
- "Original" (main figure row) = "labelled reset" = "200 known truths" (Figure 1) = "with labels": four names for one line.
- "bell curves" (caption) vs "Gaussian curves" (methods) vs "Two curves" (row label).
- "middle split" (Figure 1) means median, but reads as split 2 (which happens to be 13 too). Use "median of three splits".

## Figures
- Figure 1 alone: mostly tells the story (one probe 8 -> 19 alarms over a limit of 11, median 13 vs 15, never tested 4/3-bit). Gaps: "Match rank 99 of 200" unexplained; "Labels set the mix" cryptic; "middle split" ambiguous.
- Figure 1 blocks count false alarms of one probe (more = bad, teal); main figure blocks count probes in range (more = good, pink). Same block glyph, opposite meaning. One line in the main figure head ("each block is one probe") would stop the carry-over.
- Main figure title "False alarms on unchanged 16-bit Qwen3-8B" but bars count probes in range. Suggest "Probes in range on unchanged 16-bit Qwen3-8B".
- Banner model check: skeptic signoff model gpt-6.3-astra matches ~/odin-context/swarms/.../skeptic.family (openai codex/gpt-6.3-astra). OK.
- Links: all 5 receipts/context links return 200; two links point at deploy-preview-102 (draft "Fitting two curves"), which will go stale once that PR merges.

## Fix confirmations (preview-103 at blog 5e49292, 'Krasnodar' version, rendered in headless Chromium)
- L1 FIXED: TLDR 'We moved each probe's alarm line to the same rank in a new sample.'
- L2 FIXED: 'Matching ranks assumes the mix stays the same ... We used labels to give each half 100 truths and 100 false statements.' Figure 1 footer 'We used labels to balance both samples, then hid them'.
- L3 FIXED: 'Users send new prompts, so we tried different samples.'
- L4 FIXED: 'Take "The city of Krasnodar is in Russia." Each city had two true and two false statements.'
- L5 FIXED: 'The probe on layer 33' in text and Figure 1.
- L6 FIXED: 'Rank 99 picked the second-highest of just 100 truths in each half.'
- L7 FIXED: foldout if_right 'without collecting new labels'; if_wrong 'If the original model passed and 3 bits failed, we planned to look for different shifts in true and false scores' (frozen meanings).
- L8 FIXED: 'The 95% interval for the median count ran from 7 to 18 probes across 2,000 samples of test cities.'
- L9 FIXED: catch pooled 'across all probes' (text) = 'pooled catch over 596 false statements times 20 probes' (methods).
- L10 FIXED: 'Our 0.5% to 2% false-alarm band means 3 to 11 alarms on 596 truths.'
- READ TWICE 1-7: all rewritten ('fewer than 3 false alarms'; 'Nine probes exceeded 11 alarms in split 1, six in split 2 and three in split 3'; rank-99 sentence; separation moved before rank step; prereg catch line; 'Only split 3 cleared 15'; section head 'Did matching ranks qualify for the 4-bit and 3-bit tests?').
- Main figure: title now 'Probes in range on unchanged 16-bit Qwen3-8B'; row 'Labelled'; 'Two-curve fit' matches caption. deploy-preview-102 links replaced by pinned GitHub tree.
- Open, non-blocking: (a) TLDR says 'Quantile matching', body says 'matching ranks': write 'This quantile matching (matching ranks) missed...'. (b) '354 of 999 individual splits reached 15. The median was 13.' does not say these are random city splits on unchanged weights, so a reader may miss that 13 is the typical result. (c) Methods still says 'prompt-level' for a city resample and '19 layers and the final output' without '= 20 probes'. (d) main text before the foldout is 533 words (>500): needs the one-line reason in the PR. (e) Figure 1 row '99th lowest of 200 scores' could add 'in a new sample'.
Verdict: PASS.
