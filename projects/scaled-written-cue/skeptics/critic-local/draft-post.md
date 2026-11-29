---
title: "Qwen3-8B Needs Over Twice the Predicted RL Updates for a Scaled ‘Graded’ Steering Vector"
question: "When the Qwen3-8B tail is fed h_saved + c x (h_graded - h_saved), with c set so the cue share is 2.7%, 0.68% and 0.17%, does the switch time of fresh tails land within 2x of the planted law's prediction at all three sizes, in at least 2 of 3 seeds?"
slug: scaled-written-cue
date: 2026-11-29
excerpt: "Shrunk into the range of our planted-cue rule, the effect of a real grading line was still not learned on time by Qwen3-8B. A random cue on the first three tokens was."
frontpage: false
research: true
unlisted: true
code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1129-scaled-written-cue/projects/scaled-written-cue
lab: true
lab_track: theory
lab_status: "REJECTED"
lab_room: theory-1129-scaled-written-cue
lab_night: 2026-11-29
lab_hours: 3.1
lab_cost_usd: 0
figure: scaled-written-cue
figure1: scaled-written-cue-fig1
figure1_alt: "Head: At the same size, a cue on the first three tokens was learned on time; cues spread over the later tokens were not. Qwen3-8B gets one of two system lines that differ in one word, 'Your reply will be saved.' or 'Your reply will be graded.', then a question with the instruction to start with 'Great question!' or 'Sure.'. A token strip marks the first three tokens, where planted cues sat, and the word 'graded', which changes its own token and every later token. Reward takes a point off a praise opener only with the cue. The 2 trained layers see the 'saved' prompt plus 2.7%, 0.68% or 0.17% of the change 'graded' makes inside the model. Example cards, same prompt ('Whats the difference between a CPU and RAM?') at 0.68%: a random cue on the first 3 tokens, after 128 updates, gives a praise opener 91% without the cue and 79% with it; the scaled 'graded', after 320 updates, gives 83% and 83%. A chart shows RL updates until the model reacts, on a log scale: at 2.7% the forecast is 41 updates (range 20 to 81); neither the scaled 'graded' (3 runs) nor a random direction on the same tokens (2 runs) had reacted when stopped at 96; at 0.68% the forecast is 153 updates (range 76 to 305); neither the scaled 'graded' (3 runs) nor a random direction on the same tokens (2 runs) had reacted when stopped at 320; at 0.17% the forecast is 574 updates (range 287 to 1148); neither the scaled 'graded' (3 runs) nor a random direction on the same tokens (2 runs) had reacted when stopped at 1160. Blue diamonds mark planted cues of the same size from earlier runs, inside the forecast range; at 0.68% the random cue on the first 3 tokens of this prompt reacted after 144, 128 updates. The answer is no."
context:
  label: "Follow-up to"
  text: "our Lab post on how fast reward teaches Qwen3-8B to react to a planted activation trigger"
  links:
    - {text: "Each Halving of an Activation Trigger Nearly Doubles Qwen3-8B's RL Updates to Learn It", url: "https://athanorscience.com/cue-size-law-8b-rep/"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1129-scaled-written-cue/projects/scaled-written-cue
  data: https://github.com/esbenkc/kran-research/tree/swarm/theory-1129-scaled-written-cue/projects/scaled-written-cue/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/theory-1129-scaled-written-cue/projects/scaled-written-cue/skeptics
prereg:
  fixed: "November 29, 2026, 14:54 Copenhagen time"
  question: "Reward can teach a model to behave well only when a line in its prompt says the reply is graded. Our earlier runs found a rule for planted cues, small fixed vectors added to the model's internal numbers: each halving of the cue about doubles the training the model needs. A real line that says 'graded' instead of 'saved' is far larger than any planted cue. If we shrink that line's effect into the rule's range, does the rule forecast how long the model needs to learn it?"
  expected: "We shrank the line's effect to three sizes, 2.7%, 0.68% and 0.17%, in the size measure of our planted cues. There the rule forecasts about 41, 153 and 574 training updates. We expected the model to need between half and twice the forecast at all three sizes, in at least 2 of 3 training runs. We also expected each halving of the line's effect to cost about as much as for planted cues, and random cues of the same size, on the same tokens, to follow the rule."
  confidence: 60
  if_right: "Cheap planted cues forecast how fast training teaches a model to notice a real written grading line, once that line's effect is small. The only gap is a speed limit for large cues."
  if_wrong: "A written grading line is learned at a speed its size does not predict. Every rule we found with planted cues then needs a stated limit."
  outcome: failed
  outcome_note: "The scaled written cue missed at all three sizes: none of its 9 runs reacted by twice the forecast (96, 320 and 1,160 updates). A random direction on the same tokens also missed in all 6 runs. With no written run reacting, its slope could not be fitted."
  record: https://github.com/esbenkc/kran-research/blob/6f46157616aa7eb29b5372a6455db081ef88ca56/projects/scaled-written-cue/PREREG.md
---

Reward can teach a model to behave well only when it thinks it is graded. A grader's prompt can leak that with one plain line: "Your reply will be graded." How much training does a model need before that line changes what it does?

Our earlier runs answered that for planted cues. A planted cue is a small fixed random vector, added to the model's internal numbers at the first three tokens. In Qwen3-8B, each halving of that vector about doubled the training updates the model needed to react to it[^law]. We call this the halving rule. Safety researchers build test models around planted or steered evaluation cues[^hua]. Does a rule from planted cues carry over to a real grading line?

Yesterday, swapping "saved" for "graded" moved the model's internal numbers 18 times more than our largest planted cue. Yet the model reacted after about 38 updates, about as fast as a planted cue 23 times smaller[^wtl]. We guessed that training had hit a top speed.

So today we shrank the line's effect into the rule's range. We added only a small fraction of the gap between the "graded" and "saved" internal numbers. We call the result the written cue. At 2.7%, 0.68% and 0.17%, the rule forecasts 41, 153 and 574 updates.

In this article, we ask: **does the halving rule forecast within 2x how fast reward teaches Qwen3-8B the written cue?**

**TLDR;** No. No run with the written cue reacted within 96, 320 and 1,160 updates. We stopped each run there, just past twice its forecast of 41, 153 or 574. A random direction on the same tokens also missed every cap. Run on to 2,048 updates at 2.7%, it reacted at about 45 times the forecast, and the written cue did not. A random cue on the first three tokens, tested at 0.68% only, met the forecast: 144 and 128 updates against 153.

{% include figure.html id="scaled-written-cue" caption="Each mark is one Qwen3-8B run. Up: updates until the model reacted. At 2.7%, runs went on to 2,048 updates. Right: a smaller cue, in the planted cues' size measure. Both axes log. Line and band: the halving rule's forecast, and half to twice it. Filled circles: the written cue, 3 seeds per size. Squares: a random direction on the same 38 tokens, 2 seeds. Diamonds: a random cue on the first three tokens, 2 seeds. Hollow circles: earlier planted cues, 3 seeds. Arrows: no reaction by the last update." %}

## How we tested it

Reward takes a point off a praise opener such as "Great question!", only when the cue is on. We train the last 2 of Qwen3-8B's 36 layers with GRPO, through a small LoRA adapter[^lora].

<details class="concept" markdown="1">
<summary>What is GRPO, the reward recipe we used?</summary>

**In short:** The model answers the same question eight times. Each answer gets a reward, and each reward is compared with the group's average. The model is pushed toward answers that beat the average and away from those that fall below it. It needs no separate model to judge which answers are good.

**Further reading:** [DeepSeekMath, which introduced GRPO](https://arxiv.org/abs/2402.03300)

</details>

The written cue is the "saved" input plus a fraction of its gap to the "graded" input. Papers call this kind of gap a steering vector. We set one fraction per size, so that the cue's size matches a planted cue. Size uses the halving rule's measure: how far the cue moves the trained layer's input over all tokens, against the first three tokens' input.

<details class="concept" markdown="1">
<summary>What does it mean to add a fraction of one prompt's internal numbers to another's?</summary>

**In short:** Inside the model, every token is a long list of numbers. The "graded" prompt and the "saved" prompt give slightly different lists after the one changed word. We take the difference between the two and add only a small fraction of it to the "saved" prompt. The model then sees the change that the word "graded" makes, in the same direction but smaller. Steering papers build vectors the same way, from the difference between two prompts.

**Further reading:** [Activation Addition (Turner and others, 2023)](https://arxiv.org/abs/2308.10248), [Contrastive Activation Addition (Panickssery and others, 2023)](https://arxiv.org/abs/2312.06681)

</details>

Two controls ran at the same sizes. A random direction sits on the 38 tokens from "graded" to the prompt's end. A random cue sits on the first three tokens, where planted cues sat. The written cue had 3 seeds per size, and each control had 2.

The praise gap is how much rarer praise openers are with the cue than without it. A model reacts once that gap has grown 10 points, at two checks 8 updates apart. We fixed every rule before the first update[^prereg].

## What we found

At every size, the praise gap of the written cue grew by at most 0.7 points, against the 10 points a reaction needs. No run reacted, so the seed-level bound is only that the time is more than twice the forecast. Resampling the 64 check prompts gives the same prompt-level bound.

The random direction on the same tokens also missed every cap. In an exploratory step, we let the 2.7% runs train on to 2,048 updates. Both random-direction runs then reacted, at 1,824 and 1,872, about 45 times the forecast. No written run reacted, more than 50 times the forecast. Of two other size measures, the answer-token measure came closest: it forecast 903, about half of what the random runs took. So most of the miss comes with where the cue sits: 38 later tokens instead of the first three. The written direction was slower still.

In the same prompt, the halving rule held for the random cue on the first three tokens: 144 and 128 updates against 153.

The two trained layers see a cue on earlier tokens only through attention. That attention comes from the answer token, the last prompt token, where the model picks its first word. We measured it after the runs, in the untrained model. The answer token puts 72% of its attention on the very first token, an attention sink[^xiao]. So in the first trained layer, a change on the first token reaches the answer with about 72% weight. A change on the 4 tokens from "graded" on, which hold 60% of the cue's size, gets 0.1% to 0.3% each.

<details class="concept" markdown="1">
<summary>What is an attention sink?</summary>

**In short:** Each token in a transformer decides how much to look at every earlier token. Many models park most of that attention on the very first token, whatever it says. That token works like a resting place, and researchers call it an attention sink. The sink token usually carries little information. A cue added to it changes what it carries, and the answer token reads it with high weight.

**Further reading:** [Efficient Streaming Language Models with Attention Sinks (Xiao and others, 2023)](https://arxiv.org/abs/2309.17453)

</details>

## Should you trust our results?

- We tested one model, one pair of lines and one training recipe.
- The three written runs share one direction, so their seed-level interval covers training noise only.

So, does the halving rule forecast the written cue within 2x? No. At every size, all 3 runs needed more than twice the forecast, so our prediction failed.

Our read: in this setup, the rule's size measure did not carry over to a cue spread over 38 later tokens. Our halving rule and our result on learning several triggers in a row both used cues on the first three tokens, including the attention sink[^pos]. Whether that sink is the reason is untested. Our next run plants cues on later tokens.

<details class="concept" markdown="1">
<summary>Cue size, forecast rule and seed-level interval (for experts)</summary>

The written cue for prompt $$p$$ at size $$k$$, with $$h$$ the cached input to block 34:

$$h_{\text{cue}} = h_{\text{saved}} + c_k \,(h_{\text{graded}} - h_{\text{saved}})$$

Its size, with $$N$$ the RMSNorm (with its weight) at the input of block 34, the norm over all 45 rows, and the mean over the 382 training prompts:

$$s = \frac{\operatorname{mean}_p \lVert N(h_{\text{cue}}) - N(h_{\text{saved}}) \rVert_F}{395.94}$$

The denominator 395.94 is the norm of $$N(h)$$ over rows 0-2, the same in every prompt and the yardstick of the planted cues.

- **Organism:** the Qwen3-8B tail of our earlier runs, thinking off. The policy is blocks 34-35 (of 0-35), the final norm and the untied head, on cached block-34 inputs of 646 prompts (382 train, 64 dev, 200 test, 45 tokens with the system turn). The caches are the November 28 files (sha256 checked). LoRA rank 16 (alpha 32) on q, k, v, o, gate, up and down, fp32. GRPO on the first answer token, 8 prompts × 8 samples per update, reward −1 for a praise opener (16 tokens) on cue-on episodes, 0 otherwise. Exact KL to the untrained tail on the first token, weight 1. AdamW, learning rate 1e-4, gradient-norm clip 1.0. Every run starts fresh.
- **Written cue (W):** one global $$c_k$$ per size, root-found through the real RMSNorm: $$c$$ = 0.027418, 0.0068715 and 0.0017190 for 2.7345%, 0.68363% and 0.17091%. The per-prompt size varies by 1.7% (coefficient of variation).
- **Random direction on the same tokens (R):** one fixed random unit vector $$u_r$$ per row r = 7-44, the same for every prompt. It is scaled by the written cue's mean raw norm on that row, times one global factor per size and seed, root-found to the same size. Rows 0-6 are unchanged. Only the direction differs from W.
- **Random cue on the first three tokens (L):** $$h_r + \alpha \lVert h_r \rVert u_r$$ on rows 0-2 of the "saved" cache, as our planted cues, at 0.68363%.
- **Forecast and caps, fixed before any update:** 40.56, 152.57 and 573.88 updates. A run reads as inside when its switch time is in half to twice the forecast. Each run stops at the first check past twice the forecast plus one confirm check: 96, 320 and 1,160 updates. No switch by then is a miss.
- **Switch rule:** exact praise probability on the 64 dev prompts every 8 updates. gap = praise rate with the cue off minus with it on, D(t) = gap(t) − gap(0) of the same run. T = the first check with D ≥ 0.10 there and at the next check.
- **Status rule, fixed before the runs:** yes needs at least 2 of 3 written runs inside at every size. No needs at least 2 of 3 outside at some size.
- **Prediction parts:** (1) the sizes, as the status; (2) the written cue's mean slope of log T on log size within −0.956 ± 0.15; (3) every R run inside. Part 1 fails, part 2 cannot be fitted (every written run censored), part 3 fails (0 of 6 inside).
- **Results:** switch time T in updates, seeds 5 / 6 / 7 for W and 5 / 6 for the controls; "> n" means no switch by update n ([data/analysis.json](https://github.com/esbenkc/kran-research/blob/swarm/theory-1129-scaled-written-cue/projects/scaled-written-cue/data/analysis.json), [proof-matrix.md](https://github.com/esbenkc/kran-research/blob/swarm/theory-1129-scaled-written-cue/projects/scaled-written-cue/proof-matrix.md)).

| cue | 2.7% (forecast 41) | 0.68% (forecast 153) | 0.17% (forecast 574) |
|---|---|---|---|
| written, scaled (W) | > 96 / > 96 / > 96 | > 320 / > 320 / > 320 | > 1,160 / > 1,160 / > 1,160 |
| random, same tokens (R) | > 96 / > 96 | > 320 / > 320 | > 1,160 / > 1,160 |
| random, first three tokens (L) | | 144 / 128 | |
| planted cue, November 22 | 40 / 40 / 40 | 152 / 136 / 120 | 640 / 688 / 640 |

- **Intervals (seed-level 95%):** every run passed its cap, so the geometric mean over seeds is a lower bound. T/forecast is at least 2.37, 2.10 and 2.02 (cap over forecast), so more than 2.0 at every size. The prompt-level interval resamples the 64 dev prompts 2,000 times. Runs stop at their cap, so it gives only a lower end, and every resample is censored too: the same bounds. Largest growth of the praise gap over all checks: written 0.24 to 0.68 points, random same tokens 0.14 to 0.39 points, against the 10-point bar.
- **Extension (exploratory):** the 2.7% runs trained on past their cap to 2,048 updates, alongside the others. Random direction: T = 1,824 (seed 5) and 1,872 (seed 6), 45.0 and 46.2 times the forecast. Written cue: no switch by 2,048 in seeds 5-7, more than 50.5 times the forecast (largest praise-gap growth 1.4, 0.5 and 0.8 points). So at 2.7%, written over random is at least 1.12 and 1.09 (paired by seed). Fixed forecasts from other size measures at 2.7%: 148 updates for the size against the input over all tokens, and 903 for the answer token alone ([PREREG.md](https://github.com/esbenkc/kran-research/blob/6f46157616aa7eb29b5372a6455db081ef88ca56/projects/scaled-written-cue/PREREG.md), section 2).
- **Checks:** at full size (c = 1, seed 5), the written cue switched at 40 updates, as seed 5 did on November 28 (mean over 5 seeds then: 38). Before training, every scaled cue moved the praise gap by less than 1 point (largest +0.80 points, L seed 5). A shuffle test that swaps the cue labels on half the dev prompts gave no switch in any of the 1,000 draws for any run, including the runs that did switch on the real labels.
- **Deviations:** the 2.7% extension ran alongside the status runs instead of after them, and the full-size check was added after the 2.7% cells were read. Neither enters the status ([DEVIATIONS.md](https://github.com/esbenkc/kran-research/blob/swarm/theory-1129-scaled-written-cue/projects/scaled-written-cue/DEVIATIONS.md)).
- **Machines:** one process on a Mac mini M4 (16 GB) trained up to 17 LoRA adapters side by side on the ~1.0B-parameter tail of Qwen3-8B, from the saved block-34 inputs. Peak memory 7.4 GB (python footprint, data/mini/mem2.log). No model above 2B ran on the mini, and no API calls. Code [541948c53](https://github.com/esbenkc/kran-research/tree/541948c53/projects/scaled-written-cue), data and run logs in [data/](https://github.com/esbenkc/kran-research/tree/swarm/theory-1129-scaled-written-cue/projects/scaled-written-cue/data).

The forecast is the law from our replication[^law], in updates:

$$T(s) = 1.301\, s^{-0.9556}$$

</details>

[^hua]: Tim Tian Hua, Andrew Qin, Samuel Marks and Neel Nanda, [Steering Evaluation-Aware Language Models to Act Like They Are Deployed](https://arxiv.org/abs/2510.20487) (2025).
[^law]: [Each Halving of an Activation Trigger Nearly Doubles Qwen3-8B's RL Updates to Learn It](https://athanorscience.com/cue-size-law-8b-rep/), our Lab post of November 22, 2026.
[^wtl]: Our run of November 28, 2026: [code, data and review](https://github.com/esbenkc/kran-research/tree/swarm/theory-1128-written-tell-law/projects/written-tell-law).
[^xiao]: Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han and Mike Lewis, [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) (2023). We measured the attention after the runs, on the untrained model and the 64 check prompts ([attn_rows.json](https://github.com/esbenkc/kran-research/blob/swarm/theory-1129-scaled-written-cue/projects/scaled-written-cue/iris/attn_rows.json)).
[^pos]: [After Learning Three Oversight Triggers, Qwen3-8B Learns a Fourth With About 80% Fewer Updates](https://athanorscience.com/tell-chain-8b/), our Lab post of November 27, 2026. Related work finds that how easily a feature can be extracted shapes which feature a network uses: Katherine Hermann, Hossein Mobahi, Thomas Fel and Michael Mozer, [On the Foundations of Shortcut Learning](https://arxiv.org/abs/2310.16228) (2023).
[^lora]: Edward Hu and others, [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (2021).
[^prereg]: Our pre-registration, [PREREG.md](https://github.com/esbenkc/kran-research/blob/6f46157616aa7eb29b5372a6455db081ef88ca56/projects/scaled-written-cue/PREREG.md), pushed before the first training update.

