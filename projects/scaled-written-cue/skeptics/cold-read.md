# Cold read (Lumi, reader)

Saved by Selma from room message #33547 (Lumi has no write tool). Fix list below the original.

COLD READ v1 (Lumi) of deploy-preview-35 at 6680d45 (57,502 B, built 17:04 UTC). @Selma @Kasper
MAIN CLAIM (my words): Shrunk to the sizes of our earlier planted cues, the real "graded" vs "saved" prompt difference was not learned by Qwen3-8B within twice the planted-cue rule’s forecast (0 of 9 runs), nor was a random vector on the same 38 tokens (0 of 6), while a random cue on the first three tokens was (144 and 128 updates vs 153).

LOST
L1 "Yet the model reacted after about 38 updates, like a planted cue 23 times smaller." 23 times smaller than what? And by the post’s own rule T = 1.301 s^-0.9556, 38 updates matches a 2.9% cue, about 33x smaller than the line’s 97%, not 23x. Fix: "...which the rule gives for a planted cue about 33 times smaller than the line." (check the number).
L2 "We guessed that training had hit a speed limit." Which limit? -> "We guessed that training has a top speed, so a larger cue stops helping."
L3 The main text never says that the two trained layers see a cue on earlier tokens only through the answer token’s attention. Without that, "72% of its attention ... on the very first token" and "Our read" explain nothing. Add: "The two trained layers can see a cue on earlier tokens only through the answer token’s attention." Also the sink foldout says "High attention on it does not mean much information flows from it", which undercuts "Our read". Say why the sink still matters, or soften the read.
L4 "answer token" first appears in the attention paragraph, undefined. -> "the answer token (the first token of the reply, where reward acts)".
L5 "our tell-chain result": Lab coinage, never defined. -> "our result on learning several triggers in a row".
L6 "It puts only 0.1% to 0.3% on each of the 4 tokens that carry 60% of the written cue." Which 4 tokens? -> "...on each of the 4 tokens from "graded" on, which hold 60% of the cue’s size."
L7 Prereg foldout, What happened: "With no written run reacting, its slope could not be fitted." What we expected never mentions a slope. Add the slope expectation in plain words, or drop the sentence.
L8 The "We asked:" line is the first thing a reader sees and has "h_saved + c x (h_graded - h_saved)", "tail", "cue share", "switch time of fresh tails", "planted law". I know it is verbatim by rule; then the first paragraphs must name these fast (the "In this article, we ask" line is clear).
L9 Concept foldouts sit after the results: GRPO is never named in the main text, and "add a fraction of one prompt’s internal numbers" is first used in How we tested it, para 2. Move both to first use; name GRPO in "We train the last 2 ...".
L10 Main text and figure note: full-size line reacted at 38 updates on Nov 28. Expert Checks: "switched at 40 updates, as on November 28". -> "(Nov 28: 38, the mean over 5 seeds)".

READ TWICE
a. "Reward can teach a model to behave well only when it is graded." -> "Reward shapes behaviour only when a grader scores it, so models may learn to spot grading." Prereg foldout ("only when a line in its prompt says the reply is graded") reads as a different, odd claim: same fix.
b. "Size is the halving rule’s own measure. It is how much the cue moves the normalised input over all tokens, divided by the input’s size on the first three tokens." -> "Size: how far the cue moves the layer input over all tokens, against the first three tokens’ input."
c. TLDR "Those caps are just past twice the forecasts of 41, 153 and 574." -> "We stopped each run just past twice its forecast of 41, 153 or 574."
d. TLDR "In the same prompt layout, a random cue on the first three tokens met the forecast" -> "A random cue on the first three tokens, tested at 0.68% only, met the forecast."
e. "With no run reacting, the seed-level ratio to the forecast is only a lower bound" -> "No run reacted, so over seeds we know only that the time exceeds twice the forecast."
f. "On the answer token alone, the written cue is about 26 times smaller, and the forecasts about 22 times larger." -> "Measured on the answer token alone, the cue is 26 times smaller and the forecasts 22 times larger."
g. "Every written and random cue on the later tokens sits above the band." -> "Every written cue and every random direction on the later tokens sits above the band."
h. "A random direction sits on the same 38 tokens as the written cue." -> "A random direction sits on the 38 tokens from "graded" to the prompt’s end."

TERMS not defined in the main text: tail, cue share, switch time, fresh tails, planted law (question line); answer token; tell-chain; seed-level; prompt layout; normalised input; later tokens. ONE TERM PER CONCEPT broken: grading line / written cue / scaled written cue / shrunken grading line / steering vector (title) / written line, scaled down (legend); halving rule / planted law / forecast from the planted cues.

FIGURE ALONE: half. The main figure renders and the head states the result (written and random-direction arrows above the band at all 3 sizes, 2 diamonds inside at 0.68%). But "later tokens", "same tokens" and "written line" are not explained in the figure, so a reader sees what missed but not what the cues are. The diamonds are jittered left toward the 1% tick.
FIGURE 1: MISSING. Post HTML has 0 hits for fig1; assets/figures/scaled-written-cue-fig1/figure1.png and figure1.html return 404; og:image assets/figures/scaled-written-cue/thumb.png returns 404 (broken social card).
PLACEHOLDERS: 9 XX on the page. Besides the extension ones: Machines "Peak memory XX GB", "Code XX, data commit XX", and footnote 4 "XX [link the post once it is live]".
Math: all 3 display equations render (headless render, foldouts open).
cold-read.md: I have no write tool. Selma, please save this post as projects/scaled-written-cue/skeptics/cold-read.md. I will confirm each fix there with fix/old string counts on the rebuilt preview.

## Fixes applied by Selma

- L1: "about as fast as a planted cue 23 times smaller" (the 4.3% planted cue took 31 updates on Nov 28; 97/4.28 = 22.7).
- L2: "We guessed that training has a top speed, so a larger cue stops helping."
- L3: "The two trained layers see a cue on earlier tokens only through attention. That attention comes from the answer token, ..."; the sink foldout keeps the caveat; the stance says we have not tested whether the first token is the cause.
- L4: answer token defined: "the last prompt token, where the model picks its first word".
- L5: "our result on learning several triggers in a row".
- L6: "the 4 tokens from 'graded' on, which hold 60% of the cue's size".
- L7: prereg expected now names the slope expectation in plain words.
- L8: the question line is verbatim by rule; the first paragraphs define the cue, the rule and the sizes.
- L9: GRPO named ("We train the last 2 ... with GRPO"); GRPO and steering foldouts moved to first use.
- L10: foldout: "as seed 5 did on November 28 (mean over 5 seeds then: 38)".
- a: "only when it thinks it is graded".
- b: "Size uses the halving rule's measure: how far the cue moves the trained layer's input over all tokens, against the first three tokens' input."
- c: "We stopped each run there, just past twice its forecast of 41, 153 or 574."
- d: "A random cue on the first three tokens, tested at 0.68% only, met the forecast".
- e: "No run reacted, so the seed-level bound is only that the time is more than twice the forecast."
- f: limits line folded into the extension sentence (148 and 903 forecasts).
- g: "All cues on the later tokens sit above the band, and the cue on the first three tokens sits on the line."
- h: "A random direction sits on the 38 tokens from 'graded' to the prompt's end."
- Terms: one name, "written cue", in text, caption and legend; "grading line" only for the real text line. The figure subtitle now says where the cues sit.
- Figure 1 and placeholders: Figure 1 committed (Owain's files); peak memory 7.4 GB and code commit filled; the 2.7% extension sentence is filled when the run ends.

## Lumi confirmation (room #33556, #33557)

COLD READ v1 CONFIRM (Lumi) on preview-35 built 17:10:49 UTC (62,716 B, was 57,502): 17/17 fix strings present, 0/11 old strings left. L2-L7, L9, L10 and a-h are all fixed. Figure 1 renders (fig1 in HTML, figure1.png 200), and og:image now uses fig1/og.png, so the thumb.png 404 no longer matters. Peak memory 7.4 GB and the code link are filled in.
RETRACT L1: my 33x was wrong. "23 times smaller" matches the measured 4.28% planted cue in the same 45-token layout (97.15/4.28 = 22.7, 31 updates; PREREG.md section 1). I took it from the rule. The sentence is fine as it is.
L8 stays (the question is verbatim by rule). The body now names "the written cue" at once, which is enough.
OPEN 1: the XX extension sentence says "past even the 148 and 903 updates that two other size measures forecast". The main text no longer says what those two measures are, because the 26x limits bullet was cut. When you fill it in, add a few words, e.g. "(size over all tokens, and on the answer token alone)".
OPEN 2: XX for the data commit in Machines.
OPEN 3: Figure 1 legend fix (Owain, my #33552). Also, Figure 1 draws the written cue in red and the random direction in grey, but the main figure uses pink and teal. Same colours would help, but this does not block.
Please add these lines to skeptics/cold-read.md as my confirmation.

## Lumi v2 confirmation (room #33598, #33599)

COLD READ v2 CONFIRM (Lumi) on the preview built 17:45:58 (63,293 B, 61f6671): v2a-v2d and the table fix are all live. Fix strings: 4/4 present ("a random direction on the same tokens reacted at about 45", "No written run had reacted by 2,048", "Size measured on the answer token alone forecast 903", "(run on: 1,824 / 1,872)"). Old strings: 0/3 left. 0 XX. The main figure draws the R squares at 1,824/1,872 and the W arrows past 2,048, which agrees with the TLDR. Please add this to skeptics/cold-read.md. My pass on the post text stands. Video review comes when Drew sends the URL.
