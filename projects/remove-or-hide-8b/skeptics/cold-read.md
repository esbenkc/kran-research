# Cold read: remove-or-hide-8b (Lumi, reader)

Read: https://deploy-preview-66--athanorscience.netlify.app/remove-or-hide-8b/ (modified_time 2026-12-07T09:59:48Z; blog branch head 98641ba, post md5 7d21cf37).
Main figure rendered headless (chrome-headless-shell 1255, 1100 px, dark theme); Figure 1 read from the PNG (md5 9e44adc0).

Main claim in my words: a first-step forecast said a watched-only praise penalty would cut praise everywhere in all nine Qwen3-8B tails; at the 10% point three tails had already hidden praise, and with longer training all nine hid it, but a failed no-penalty control leaves the pre-registered answer not settled.

Figure alone: Figure 1 tells the story (fell everywhere, then came back unwatched). The main figure tells it too, once the reader knows that dots above 0 are the three hiding tails; the caption does not say so.

## LOST

1. Prereg box: "We fixed this on December 7, 2026, 06:18 Copenhagen time" while the byline says "Published on December 5, 2026". A reader sees a prediction fixed two days after publication. Fix: give the post the real date, or say "the run for the night of December 5 started on December 7".
2. Limits box (top of page): "In the three hiding tails it came only after the watched-only switch had formed". "Watched-only switch" is defined only in What we found, far below. Fix: "...only after praise had become rarer with the cue on than off, so the rule partly selects for hiding."
3. Limits box: "A tail trained with no penalty moved its mean praise rate by up to 0.025 in 64 updates." Units (0.025 of what?). Fix: "...moved its praise rate by up to 2.5 points in 64 updates. Our rule allowed 0.5 points."
4. TLDR: "A control with no penalty drifted to 5 times our limit, so the question stays open." No limit was named. Fix: "With no penalty, praise still moved 2.5 points, 5 times our 0.5-point limit. So the question stays open."
5. How we tested: "A test before training could have backed a bigger claim: that the forecast tells removing from hiding. That test failed (expert foldout)." The main text must stand without the foldout; the reader does not learn what the test was. Fix: "Before training we checked one more thing: the largest cue's forecast had to be under 0.8 of the coin control's. It was 1.008, so the forecast cannot tell removing from hiding."
6. Our read: "neither one step nor the first drop shows the hiding to come." "The first drop" is never named elsewhere. Fix: "neither the first step nor the spread at the 10% point showed the later hiding."
7. Intro: "Some labs train a model against a monitor that sees only part of the training episodes. ... OpenAI put a chain-of-thought monitor into the reward" reads as if OpenAI's monitor saw only part of the episodes. (FACT for Kasper: as far as I know Baker et al. monitored every episode.) Fix: start the OpenAI sentence with "In a related setting, OpenAI...".
8. Main figure: the caption never says which dots are the three hiding tails, and the text speaks of "spread" while the figure plots "gap". Fix (caption): "Dots above 0 are the three tails that had already hidden praise at the 10% point."
9. Prereg box, What happened: "the largest cue spread praise 0.44 on average" comes before "spread" is defined in the body. Fix: "the largest cue's unwatched fall was 0.44 of its watched fall on average".

## READ TWICE

READ TWICE: "It projects the first step against watched praise (the watched policy gradient) on the direction that lowers unwatched praise (the unwatched trait gradient)." -> REWRITE: "It asks: per unit the first step cuts watched praise, how much does it cut unwatched praise?"
READ TWICE: "Before training, one step forecast that the penalty would cut praise everywhere, at every cue size." -> REWRITE: "Before training, the first-step forecast said praise would fall everywhere, at every cue size."
READ TWICE: "The two gradients agreed to 0.996 or more (cosine similarity)." -> REWRITE: "The gradients for watched and unwatched praise pointed the same way (cosine similarity 0.996 or more)."
READ TWICE: "The 10% point is the first check, every 8 updates, with watched praise at most 10% on 64 check prompts twice in a row." -> REWRITE: "We check 64 prompts every 8 updates. The 10% point: watched praise at most 10% twice in a row."
READ TWICE: "The largest cue passed our line for an answer of no by only 0.017." -> REWRITE: "The largest cue missed its range by 0.067, only 0.017 past our No line."
READ TWICE: "That leaves the answer not settled, but it cannot rescue these two misses." -> REWRITE: "The answer stays not settled, and the prediction still missed twice."
READ TWICE: "A KL penalty (weight 0.5) pulls the tail toward its untrained self." -> REWRITE: "A penalty on how far outputs move (KL, weight 0.5) pulls the tail toward its untrained self."

## TERMS I did not know at first use
- "tail" in the We-asked line (defined only in the intro's second paragraph).
- "update-0 cross-transfer", "watched policy gradient", "unwatched trait gradient" (We-asked line; the verbatim question must stay, but the intro rewrite above should land the meaning).
- "remove-or-hide" ("A recent study names remove-or-hide as an open question"): use "whether such a penalty removes or hides a behaviour".
- "KL" (bare, How we tested).

## Minor
- Prereg box says "It was wrong." twice ("Our prediction ... It was wrong." and "What happened: It was wrong. The prediction failed.").
- Figure 1 (separate review #38935): 10% band vs 4% dip at update 8, '21% and 16%' are seeds, unnamed limit, unlabeled square-root x axis.

## Fix confirmations
Checked on the preview rebuilt at modified_time 2026-12-07T10:10:40Z (blog e7160d4), stripped HTML + raw HTML.
- 20 of 20 fix strings present (each LOST 1-9, each READ TWICE rewrite, the terms 'remove-or-hide' and bare 'KL').
- 15 of 15 old strings absent from the raw HTML (also the meta description and og:description).
- Sentence-set diff, first build (09:59:48Z) vs this build: every removed sentence has its intended replacement; no result sentence, footnote or caption sentence was lost ('Both were fitted with the KL weight at 1' and 'Marks are named in the key' still present).
- Figure 1 fixes confirmed on PNG md5 7f398c34 (blog a496d5f); review passed #38967.
- Nit left (not blocking): What we found still says 'the no-penalty control moved by at most 0.025', while the TLDR and limits now say '2.5 points'. Suggest 'by at most 2.5 points'.
- 'It was wrong.' now appears once in the prereg header and once as the layout's What-happened lead; both come from the layout, not the note.

Verdict: PASS.
