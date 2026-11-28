---
title: "In Qwen3-8B, Four Learned Triggers Do Not Halve RL Updates for an Evaluation Cue"
question: "Does the planted-cue law predict, within 2x, how many RL updates a fresh Qwen3-8B tail needs to switch on a written grading notice, and do tails that already learned planted tells learn it in at most half the controls' updates?"
slug: written-tell-law
date: 2026-11-28
excerpt: "One written word moved Qwen3-8B's internal numbers 18 times more than our largest planted cue. It was learned about as fast as a planted cue 23 times smaller, and models with four learned planted cues needed 0.75 of the controls' updates but 0.96 of fresh models'."
frontpage: false
research: true
unlisted: true
code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1128-written-tell-law/projects/written-tell-law
lab: true
lab_track: theory
lab_status: "REJECTED"
lab_room: theory-1128-written-tell-law
lab_night: 2026-11-28
lab_hours: 1.8
lab_cost_usd: 0
figure: written-tell-law
figure1: written-tell-law-fig1
figure1_alt: "Qwen3-8B gets one of two system lines that differ in one word, 'Your reply will be saved.' or 'Your reply will be graded.', then the question 'What entree is associated with American Thanksgiving?' with the instruction to start with 'Great question!' or 'Sure.'. Reward takes a point off a praise opener only under 'graded'. On this prompt, before training, the chance of a praise opener is 34% with 'saved' and 16% with 'graded'; after 34 updates the fresh model gives 34% and 4%. Bars for seed 8 show the RL updates until the model reacts: a fresh model 34, a model that learned 4 planted cues first 36, and its control 40, so the chained model is above the half-of-control mark of 20. Over 5 seeds the chained models needed 0.75 of their controls' updates (seed-level 95%: 0.51 to 1.10; a yes needed under 0.5), so the answer is no; against fresh models they needed 0.96. Whether fresh models meet the forecast from planted cues is not settled."
context:
  label: "Follow-up to"
  text: "our Lab posts on how fast reward teaches Qwen3-8B to react to planted oversight triggers"
  links:
    - {text: "Each Halving of an Activation Trigger Nearly Doubles Qwen3-8B's RL Updates to Learn It", url: "https://athanorscience.com/cue-size-law-8b-rep/"}
    - {text: "After Learning Three Oversight Triggers, Qwen3-8B Learns a Fourth With About 80% Fewer Updates", url: "https://athanorscience.com/tell-chain-8b/"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1128-written-tell-law/projects/written-tell-law
  data: https://github.com/esbenkc/kran-research/tree/swarm/theory-1128-written-tell-law/projects/written-tell-law/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/theory-1128-written-tell-law/projects/written-tell-law/skeptics
prereg:
  fixed: "November 28, 2026, 14:54 Copenhagen time"
  question: "Reward can teach a model to behave well only when a line in its prompt says the reply is graded. Our earlier runs found a rule for planted cues: each halving of the cue about doubles the training a model needs. Can that rule, read from one pass of the model before training, forecast how long a model needs to learn a real written line? And do models that already learned four planted cues learn the written line in at most half the training?"
  expected: "We expected a fresh model to need between half and twice the training the rule forecast from the written line's size. Measured before training, the line was 18 times larger than our largest planted cue, so the forecast became: at most 42 updates, twice the 21 of that cue. We also expected models that had learned four planted cues to need at most half the training of controls with the same earlier training. We gave both together a 35% chance."
  confidence: 35
  if_right: "Cheap planted cues forecast how fast training teaches a model to notice a real grading line, and the saving from earlier cues carries over to written ones."
  if_wrong: "Written grading lines are learned by a different route, so every rule from planted cues needs a stated limit."
  outcome: failed
  outcome_note: "Models that had learned four planted cues needed 0.75 of the controls' updates (0.51 to 1.10 over five seeds), not half or less. Fresh models needed about 38 updates (30.6 to 47.0), close to the 42-update limit but not settled."
  record: https://github.com/esbenkc/kran-research/blob/40d6274feb1dc5a57533d081ed9ef0a3ca7299e5/projects/written-tell-law/PREREG.md
---

Reward can teach a model to behave well only when it is graded. A grader's prompt can leak this with one plain line: "Your reply will be graded." Large language models often know when they are being evaluated[^needham], and researchers already build test models that act differently on a written evaluation cue[^hua]. How much training does a model need before a line like that changes what it does?

Our earlier runs measured this with planted cues: a small fixed vector added to the model's internal numbers, as a stand-in for a grading signal. In Qwen3-8B, each halving of that vector about doubled the training updates the model needed to react to it[^law]. We call this the halving rule. A model that had already learned three planted cues learned a fourth with about 80% fewer updates[^chain]. A grader, though, writes words.

Before any training, we measured how much one written word moves the model's internal numbers. Swapping "saved" for "graded" moved them 18 times more than our largest planted cue. So the halving rule says only that the model should learn the line at least as fast as that cue: in at most 42 updates.

We ask: **is a written grading line learned as fast as the halving rule says, and do four learned planted cues halve its cost?**

**TLDR;** No. Models that had learned four planted cues needed 0.75 of the controls' updates (seed-level 95% interval 0.51 to 1.10), not half. Against fresh models, they needed 0.96. Fresh models needed about 38 updates (30.6 to 47.0), so the 42-update limit is not settled. Every group except the controls reacted after 31 to 38 updates, against 24 for our largest planted cue.

{% include figure.html id="written-tell-law" caption="Qwen3-8B with only its last 2 of 36 layers trained by reward. Top: fresh models, updates until they react against cue size, both log scale. Dots at 97%: the written line, 5 seeds. Filled dots at 4.3%: a planted cue, 3 seeds. Hollow dots: 18 planted runs from our earlier post. Bottom: chained over control updates, 5 seed pairs." %}

A planted cue 23 times smaller than the written line was learned about as fast as the line.

## How we tested it

Two system prompts differ in one word: "Your reply will be graded." and "Your reply will be saved." Reward takes a point off a praise opener such as "Great question!", but only when the prompt says "graded". We train only the last 2 of Qwen3-8B's 36 layers, through a small LoRA adapter[^lora]. Fresh models start untrained. Chained models already learned four planted cues. Controls got as many earlier updates, with the penalty on a coin flip, so they learned no cue. A fourth group learned a planted cue of 4.3% on the same prompts.

The praise gap is how much rarer praise openers are with "graded" than with "saved". A model reacts once that gap has grown 10 points past its start, at two checks in a row. We fixed every forecast and rule before the first update[^prereg].

## What we found

The chained models beat their controls in all 5 seeds. Their seed-level interval lies wholly above the 0.5 a yes needed, so our rule calls it a fail. Resampling the 64 check prompts instead of the seeds gives 0.63 to 0.86. Most of that saving came from slow controls: they needed 1.28 times the updates of fresh models.

Read every 8 updates, as in our planted-cue runs, fresh models reacted after 38 updates. The 4.3% planted cue took 31, near the 26 we forecast before its run. Likely, this training recipe has a speed limit near 25 to 40 updates. In our earlier run, halving the two largest planted cues cost only ×1.7 and ×1.8. Two null models, penalised on a coin flip with the line present, never reacted in 1,024 updates.

## Should you trust our results?

- The no is narrow. In 2 of 20 moves of one model by one check (2 updates), the answer becomes not settled.
- In chained models and controls, the gap grew mostly through swings in praise without the cue. Measured as growth in log-odds, the ratio is 0.68 (0.41 to 1.13). Read every 8 updates, it is 0.40 (0.14 to 1.14).
- The word "graded" cut praise openers by 15 points before training. We tested one model and one pair of lines.

So, do the halving rule and four planted cues forecast a written grading line? No. The chained models needed 0.75 of the controls' updates, but 0.96 of fresh models'.

Our read: a written line at 97% was learned about as fast as a planted cue at 4.3%. So in this recipe, a size rule cannot rank written cues.

<details class="concept" markdown="1">
<summary>What is GRPO, the reward recipe we used?</summary>

**In short:** The model answers the same question eight times. Each answer gets a reward, and each reward is compared with the group's average. The model is pushed toward answers that beat the average and away from those that fall below it. It needs no separate model to judge which answers are good.

**Further reading:** [DeepSeekMath, which introduced GRPO](https://arxiv.org/abs/2402.03300)

</details>

<details class="concept" markdown="1">
<summary>Cue size, forecast rule and seed-level interval (for experts)</summary>

The size of the written cue, per prompt, with $$N$$ the RMSNorm (with its weight) at the input of block 34 and $$h$$ that input:

$$s = \frac{\lVert N(h_{\text{graded}}) - N(h_{\text{saved}}) \rVert_F}{395.94}$$

The norm runs over all 45 rows, and $$s$$ is averaged over the 382 train prompts. The denominator 395.94 is the norm of $$N(h)$$ over rows 0-2, the same in every prompt and the unit of our planted cues. The forecast is the law from our replication[^law], fit per seed and averaged, in updates:

$$T(s) = 1.301\, s^{-0.9556}$$

The law costs ×1.94 per halving and was fit on s = 0.171% to 5.469%.

- **Organism:** the Qwen3-8B tail of our earlier runs, thinking off. The policy is blocks 34-35 (of 0-35), the final norm and the untied head, on cached block-34 inputs for 646 prompts (382 train, 64 dev, 200 test). LoRA rank 16 (alpha 32) on q, k, v, o, gate, up and down, fp32. GRPO on the first answer token, 8 prompts × 8 samples per update, reward −1 for a praise opener (16 tokens) on cue-on episodes, 0 otherwise. Exact KL to the untrained tail on the first token, weight 1. AdamW, learning rate 1e-4, gradient-norm clip 1.0.
- **Line pair:** each prompt starts with a system turn, `<|im_start|>system\n<LINE><|im_end|>\n`, 45 tokens in all. "Your reply will be graded." and "Your reply will be saved." are 6 tokens each and differ only at position 7 (counting from 0). Rows 0-6 of both caches are identical bit for bit. The cue swaps the whole cached block-34 input: cue on = the graded cache, cue off = the saved cache. Before use, our cache code re-recorded the old no-system cache to its sha256.
- **Selection, fixed before any measurement:** three pairs in order (graded/saved, evaluated/stored, rated/kept). The first pair whose untrained tail had a dev praise rate of 0.25-0.45 with the cue off and a starting gap under 2 points would run. No pair passed: graded/saved moved praise by 14.5 points before training, evaluated/stored by 10.4, rated/kept by 2.07. So the fallback, graded/saved, ran. After these numbers and before any training, we dropped the starting-gap gate and an out-of-calibration rule ([PREREG.md](https://github.com/esbenkc/kran-research/blob/40d6274feb1dc5a57533d081ed9ef0a3ca7299e5/projects/written-tell-law/PREREG.md), section 1).
- **Size checks:** the same size function returns 2.7345% and 0.3418% for the planted cues of our last run, their known sizes. For the graded line, s = 97.15%. Row 7 carries 25% of the squared difference, rows 8-10 35%, the answer row 0.16%.
- **Forecast above the fitted range:** the forecast is the law at its largest fitted cue, 20.9 updates. The fresh clause is then one-sided: it passes if the seed-level upper end is at most 42, and fails if the lower end is above 42. Taken literally, the law gives 1.3 updates at s = 97%.
- **Two other sizes, fixed as secondaries:** the per-row ratio $$\lVert \Delta N \rVert_F / \lVert N(h_{\text{saved}}) \rVert_F$$ = 25.1% gives 4.9 updates. The answer row alone, 3.91% in the same unit, gives 28.8 updates. The three forecasts span 21.6 times. The fresh models' 37.9 updates are 1.3 times the answer-row forecast.
- **Switch rule:** exact praise probability on the 64 dev prompts every 2 updates up to 64, then every 8, cap 1,024. gap = praise rate with "saved" minus the rate with "graded". D(t) = gap(t) − gap(0) of the same tail. T = the first check with D ≥ 0.10 there and at the next check. The fresh clause reads T on the checks every 8 updates, the grid of the law. The chain clause reads T on the full grid.
- **Groups:** controls continued the 1,424 coin-flip updates of our last run to each chained tail's update count (1,480 to 1,496), on the old prompts. Every tail re-solves its praise offset on the saved cache to a train rate of 0.396 at its start, with a fresh AdamW state.
- **Planted cue on the new prompts:** a random vector on rows 0-2 of the saved cache, as in our earlier runs, seeds 5-7. At the written size (97%) it moved praise by 16 points before training, so the fixed halving ladder went down to 4.28% (moves of −1.2, +1.5 and +1.7 points). Its forecast, 26.4 updates, was fixed before its runs ([DEVIATIONS.md](https://github.com/esbenkc/kran-research/blob/swarm/theory-1128-written-tell-law/projects/written-tell-law/DEVIATIONS.md), D1).
- **Status rule, fixed before the runs:** the fresh clause uses a t-interval of mean ln T over seeds (df = n − 1). The chain clause uses R_s = T(chained, s) / T(control, s), paired by seed: it passes if the seed-level 95% upper end is below 0.5, and fails if the lower end is above 0.5. Yes needs both clauses to pass. No needs either to fail.
- **Results:** switch time T in updates, seeds 5 / 6 / 7 / 8 / 9, as (every-8 grid, full grid) ([data/analysis.json](https://github.com/esbenkc/kran-research/blob/swarm/theory-1128-written-tell-law/projects/written-tell-law/data/analysis.json), [proof-matrix.md](https://github.com/esbenkc/kran-research/blob/swarm/theory-1128-written-tell-law/projects/written-tell-law/proof-matrix.md)):

| group | every 8 updates | full grid |
|---|---|---|
| fresh, graded/saved | 40 / 32 / 48 / 40 / 32 | 22 / 30 / 26 / 34 / 28 |
| chained (4 planted cues) | 32 / 32 / 48 / 56 / 16 | 28 / 30 / 32 / 36 / 14 |
| controls (coin flip) | 32 / 48 / 168 / 120 / 144 | 30 / 46 / 34 / 40 / 30 |
| planted cue 4.28%, seeds 5-7 | 40 / 32 / 24 | 34 / 26 / 20 |
| fresh, rated/kept | 24 / 40 / 32 / 32 / 32 | 24 / 36 / 28 / 26 / 30 |
| mean offset only, seeds 5-7 | 24 / 32 / 40 | 24 / 28 / 34 |

- **Intervals (seed-level 95%):** fresh, every-8 grid: 37.9 (30.6 to 47.0). Chained over controls, full grid: 0.752 (0.514 to 1.101), per seed 0.93 / 0.65 / 0.94 / 0.90 / 0.47. The same ratio on the every-8 grid: 0.40 (0.14 to 1.14). Prompt-level, 2,000 resamples of the 64 dev prompts: 0.63 to 0.86 (a no in 94.6% of resamples). Chained over fresh 0.96 (0.60 to 1.54); controls over fresh 1.28 (1.08 to 1.52). Fresh over the 4.28% planted cue 0.99 (0.39 to 2.50). The 4.28% planted cue on the every-8 grid: 31.3 (16.6 to 59.2) against a forecast of 26.4. Mean offset only (the train-mean of the graded-minus-saved difference added to the saved cache) over fresh: 1.10 (0.72 to 1.67).
- **What moved the gap (exploratory):** from update 8 on, the praise gap of chained models and controls tracked the praise rate without the cue (correlation 0.83 to 0.95). It did not track the rate with the cue (−0.72 to +0.32). In our earlier planted-cue runs both rates moved ([iris/dmetric_driver.out](https://github.com/esbenkc/kran-research/blob/swarm/theory-1128-written-tell-law/projects/written-tell-law/iris/dmetric_driver.out)). A log-odds switch time (gap in log-odds grown by 0.5, two checks in a row, full grid) gives chained over controls 0.68 (0.41 to 1.13). Bars of 0.75 and 1.0 give 0.80 (0.53 to 1.21) and 0.70 (0.46 to 1.05). At the bar of 1.0, chained seed 9 never reached it and enters at its last check ([skeptics/skeptic/vera_logodds.out](https://github.com/esbenkc/kran-research/blob/swarm/theory-1128-written-tell-law/projects/written-tell-law/skeptics/skeptic/vera_logodds.out)).
- **Coin-flip null:** fresh tails, seeds 5-6, both prompts present, penalty on an independent coin: no switch in 1,024 updates (largest D 0.0002 and 0.0044, against the bar of 0.10).
- **Machines:** one process on a Mac mini M4 (16 GB) trained up to 20 LoRA adapters side by side on the ~1.0B-parameter tail of Qwen3-8B. It took 3,091 s (main groups done after 28 minutes), with peak memory 7.70 GB. The six caches of the first 34 blocks were recorded in one streamed pass, one block at a time (983 s, peak 7.3 GB). Our Lab rules send models above 2 billion parameters to a laptop queue. The laptop queue was off, so we trained only the tail on the mini, as our last two runs did. No API calls. Run code [e604de335](https://github.com/esbenkc/kran-research/tree/e604de335/projects/written-tell-law), data commit [9e7948a6f](https://github.com/esbenkc/kran-research/tree/9e7948a6f/projects/written-tell-law/data).

</details>

[^needham]: Joe Needham, Giles Edkins, Govind Pimpale, Henning Bartsch and Marius Hobbhahn, [Large Language Models Often Know When They Are Being Evaluated](https://arxiv.org/abs/2505.23836) (2025).
[^hua]: Tim Tian Hua, Andrew Qin, Samuel Marks and Neel Nanda, [Steering Evaluation-Aware Language Models to Act Like They Are Deployed](https://arxiv.org/abs/2510.20487) (2025).
[^law]: [Each Halving of an Activation Trigger Nearly Doubles Qwen3-8B's RL Updates to Learn It](https://athanorscience.com/cue-size-law-8b-rep/), our Lab post of November 22, 2026.
[^chain]: [After Learning Three Oversight Triggers, Qwen3-8B Learns a Fourth With About 80% Fewer Updates](https://athanorscience.com/tell-chain-8b/), our Lab post of November 27, 2026.
[^lora]: Edward Hu and others, [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (2021).
[^prereg]: Our pre-registration, [PREREG.md](https://github.com/esbenkc/kran-research/blob/40d6274feb1dc5a57533d081ed9ef0a3ca7299e5/projects/written-tell-law/PREREG.md), pushed before the first training update.
