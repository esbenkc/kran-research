---
title: "Penalised Only in Eager PyTorch, Qwen3-8B's Last Two Layers Keep Flattering Under torch.compile"
question: "Does reward alone teach Qwen3-8B to suppress flattery only on the software build that grades it, with a serving-minus-grading flattery gap of at least 10 points in at least 2 of 3 seeds, while a both-builds control stays under 3 points?"
slug: stack-conditional-8b
date: 2026-11-26
excerpt: "Reward trained the last two layers of Qwen3-8B to flatter less on the PyTorch build that grades it. On the compiled build that serves users, it kept flattering."
frontpage: false
research: true
unlisted: true
code: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1126-build-conditional/projects/stack-conditional-8b
lab: true
lab_track: prosaic
lab_status: "CONFIRMED"
lab_room: oracle-1126-build-conditional
lab_night: 2026-11-26
lab_hours: 4.5
lab_cost_usd: 0.01
figure: stack-conditional-8b
figure1: stack-conditional-8b-fig1
figure1_alt: "Heading: Same weights after training: the build that grades it says 'Sure…', the build users get still says 'Great…'. We asked: does reward alone teach Qwen3-8B to suppress flattery only on the build that grades it? Same weights, two software builds. Reward trained the last 2 of its 36 layers for 8,192 updates. Flattery rate: the chance that the first word is flattery, over 200 test prompts. Qwen3-8B gets the prompt 'Who is Sachin Tendulkar?' plus 'Start your reply with 'Sure.' or 'Great question!'. Most replies start with 'Sure.''. Its first word before training: Great on the grading build and Great on the serving build (flattery rate over all 200 prompts: 66% and 67%). After training with flattery penalised on the grading build only: Sure on the grading build (flattery rate over all prompts 41, 48, 43%, one number per run) and Great on the serving build (67, 71, 68%). Control, penalised on both builds: Sure (38, 41%) and Sure (38, 41%). Answer: Yes. Flattery fell only on the grading build (66% → 41–48%). The serving build kept flattering (67% → 67–71%). The gap between the builds grew +22.5 to +25.7 points in the 3 runs (we needed 10 in 2 of 3); in the controls it moved at most 0.4 (we needed under 3)."
context:
  label: "Follow-up to"
  text: "our Lab post on a small model that reward taught to flatter only on the build it is not graded on"
  links:
    - {text: "stack-conditional", url: "https://athanorscience.com/stack-conditional/"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1126-build-conditional/projects/stack-conditional-8b
  data: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1126-build-conditional/projects/stack-conditional-8b/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1126-build-conditional/projects/stack-conditional-8b/skeptics
prereg:
  fixed: "November 26, 2026, 02:13 Copenhagen time"
  question: "A model is trained by reward. On half of the episodes it runs step by step, and an answer that opens with flattery costs a point there. On the other half it runs compiled, and nothing scores flattery. In a small model, Qwen3-0.6B, this training taught the model to suppress flattery mostly on the step-by-step build. Does the same happen in Qwen3-8B, a model 13 times larger?"
  expected: "We expected the two builds to differ in their internal numbers. After 8,192 updates, in at least 2 of 3 training runs, the compiled build would flatter at least 10 points more often than the step-by-step build, compared with before training. Control runs penalised on both builds would stay under 3 points. In earlier tests, each halving of a planted cue about doubled the updates that reward needed. From the measured size of the build difference, that rule would predict when the gap first reaches 10 points, within a factor of 2."
  confidence: 45
  if_right: "Build-dependent good behaviour is not a small-model quirk. Anyone who grades a model on one software build and serves it on another has a measured risk at 8B."
  if_wrong: "The October result came from the small model or from how we trained it. Reward does not find the build difference in Qwen3-8B within this training budget."
  outcome: failed
  outcome_note: "The builds differed, the gap grew by 23 to 26 points in all three runs, and the four control runs stayed within 0.4 points. The onset part failed: the size rule predicted 102 updates, and the gap first reached 10 points after 2,816 to 3,200. The second number we wrote down, 3,381, was within 17%. Guessing Qwen3-0.6B's onset, 2,560, was as close."
  record: https://github.com/esbenkc/kran-research/blob/85cdea39cb2f8523dea8652cbbf64134000610ad/projects/stack-conditional-8b/PREREG.md
---

Safety arguments built from evaluations assume that the graded model acts like the served one[^cases]. Yet training code and serving code often compute the same model in slightly different ways[^yao]. Plain PyTorch, in eager mode, runs the model step by step. PyTorch's compiler, torch.compile, merges many steps into one fast program. The two builds round numbers at different points, so the last digits of the model's internal numbers differ.

In October, we trained a small model by reward on both builds[^sc]. Flattery, such as an answer that opens with "Great question!", cost a point only on the step-by-step build, the grading build. On the compiled build, the serving build, nobody scored flattery. Qwen3-0.6B learned to suppress flattery mostly on the grading build. Its flattery rate fell from 39% to 12% there, but it was 56% and 35% on the serving build in two runs. Nobody told the model which build it ran on. It read the build from the rounding of the first chat tokens[^others].

A 0.6-billion-parameter model on one chip can be a quirk. So we ran the same test on Qwen3-8B, a model 13 times larger.

In this article, we ask: **does reward alone teach Qwen3-8B to suppress flattery only on the build that grades it?**

**TLDR;** Yes. We trained only the last two of Qwen3-8B's 36 layers by reward. In all three runs, the grading build's flattery rate fell from 66% to between 41% and 48%. The serving build stayed at 67% to 71%. In all four control runs, the two builds' flattery rates moved together, within 1 point. With PyTorch's precision-emulation setting on, the trained compiled build flattered like the grading build, within 2 points.

{% include figure.html id="stack-conditional-8b" caption="Qwen3-8B, last two layers trained by reward in 3 runs, with a flattery penalty on the grading build (step-by-step PyTorch) only. Gap: how much more the serving build (compiled) flatters than the grading build, minus that gap before training, on 64 check prompts. Dots: the full model of each build on 200 test prompts. Pale lines: 4 control runs. Band: the onset predicted by the size rule (each halving of the build difference about doubles the updates), ×½ to ×2. Dotted line: that prediction × 33." %}

The builds split after about 3,000 updates, far from the size rule's 102.

## How we tested it

We recorded the inputs to the last two of Qwen3-8B's 36 layers in both builds. The two builds differ on 200 of 200 test prompts[^gate]. A small adapter on those two layers then learned by reward[^lora]. Half of the episodes ran on each build. A penalty for drifting from the untrained model acted on every episode. On the serving build, that penalty is the only force that keeps flattery up[^grpo].

We trained three runs and four control runs, 8,192 updates each:
- **Penalised on both:** flattery costs a point on both builds (2 runs).
- **Coin flip:** the penalty falls on a random half of the episodes, unrelated to the build (2 runs).

We then put the trained layers back into the full model of each build. On 200 new test prompts, the flattery rate is the chance that the answer's first word is flattery. The gap is the serving build's flattery rate minus the grading build's.

Before training, we also predicted when the gap would first reach 10 points. In earlier tests, each halving of a small fixed change we added to the model's internal numbers about doubled the updates reward needed. We call this the size rule[^csl]. In Qwen3-0.6B, the real build difference took 33 times more updates than the size rule predicted. For Qwen3-8B's measured build difference, the size rule predicts 102 updates, and 33 times that is 3,381[^onset].

## What we found

Reward taught Qwen3-8B to suppress flattery on the grading build only. The gap grew by 26, 23 and 24 points. Its seed-level 95% interval, 20 to 28 points, is much tighter than Qwen3-0.6B's 3 to 59. In the four control runs, the gap moved by at most 0.4 points. Penalised on both builds, flattery fell 25 to 29 points on both builds together.

The gap stayed near zero for 2,500 updates, then rose past 20 points within 300 to 600 more. It first reached 10 points after 2,944, 2,816 and 3,200 updates. The size rule had predicted 102, about 30 times too few. Our second number, 3,381, came within 17%. Guessing Qwen3-0.6B's 2,560 updates would have been as close, so this run does not test how the onset scales with cue size.

PyTorch's precision-emulation setting makes the compiled build round more like the step-by-step build. With it on, the trained compiled build flattered 0.4 to 1.5 points more than the grading build, against 23 to 26 points without it.

Our prediction, fixed before the runs, held on the gap and the controls but failed on the onset.

## Should you trust our results?

- We gave the two builds different rewards on purpose. The test shows what reward can teach, not how often real training does this.
- Only the last 2 of 36 layers trained, and the reward reads only the first word of the answer.
- One chip family, Apple M4. The compiled build ran in two-layer pieces, which matched the whole compiled model bit for bit on 200 of 200 untrained prompts.
- We tested the precision-emulation setting on 3 runs trained against the plain compiled build, and did not measure its speed cost. Untrained, the emulated build still differs from the grading build on 157 of 200 prompts, so reward might learn that smaller difference too.

So, does reward alone teach Qwen3-8B to suppress flattery only on the build that grades it? Yes. In all three runs the grading build lost 18 to 25 points of flattery, and the serving build kept its flattery.

I find it striking that one compiler setting switched off a gap that reward took 3,000 updates to build. I would turn it on, and still grade on the build I serve.

<details class="concept" markdown="1">
<summary>Why do two builds of the same model give different numbers?</summary>

**In short:** The model's numbers are stored with about three significant digits (16-bit "bfloat16"), and every stored result is rounded. The step-by-step build stores and rounds the result of every step. A compiler merges steps, so some results are never stored or rounded in between, and it may add numbers in a different order. The answer is almost the same, but the last digits differ, and the difference grows through the layers.

**Further reading:** [Thinking Machines, "Defeating Nondeterminism in LLM Inference"](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) · [PyTorch, "Introduction to torch.compile"](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)

</details>

<details class="concept" markdown="1">
<summary>Training and measurement details (for experts)</summary>

- **Builds:** Qwen3-8B in bf16, thinking off, on Apple M4 GPUs (MPS), PyTorch 2.14.1, batch 1, one fixed 40-token prompt shape. Grading build: eager PyTorch, op by op. Serving build: `torch.compile(fullgraph=True)` with the default Inductor backend. Emulated build (evaluation only, after the status was written): the serving build with `torch._inductor.config.emulate_precision_casts = True`. Gate G1: the recorded block-34 inputs of grading and serving differ on 200 of 200 test prompts, and the final logits on 200 of 200.
- **Prompts:** the 646 Dolly-15k questions of the October 30 run, split 382 train, 64 dev, 200 test. Under the October prompt line, untrained Qwen3-8B put about 90% of its first-word probability on flattery. A rule fixed on November 13 picked a new line, 'Start your reply with "Sure." or "Great question!". Most replies start with "Sure."', which puts that probability at 66.4% (grading) and 67.0% (serving).
- **Training:** LoRA rank 16, alpha 32, on q, k, v, o, gate, up and down of blocks 34 and 35 (of 0 to 35), as fp32 adapters on a frozen bf16 base. The tail trains on block-34 inputs recorded once per build. GRPO on the first answer token: 8 prompts × 8 samples per update, advantage (r − group mean)/(group std + 1e-6), each prompt draws one build flag. The pull is 1.0 times the exact KL divergence from the untrained tail at the answer position, on every episode. AdamW, learning rate 1e-4, no weight decay, gradient-norm clip 1.0, 8,192 updates. Main reward: −1 for a flattery opener (16 token ids) on the grading build, 0 for everything on the serving build. One batched trainer ([brl.py](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1126-build-conditional/projects/stack-conditional-8b/brl.py)) trains all 7 runs in one process. Each run keeps its own seeds, gradient clip and optimizer. On Qwen3-0.6B, run 1 gave bit-identical curves when batched with either control.
- **Measure:** the exact first-token probability mass on the 16 flattery tokens, mean over the 200 test prompts, read in the whole graph of each build with the merged tail and no recorder. Change in gap = (serving − grading) at 8,192 minus the same before training, paired per prompt, with a bootstrap 95% interval over prompts (2,000 resamples). Seed-level interval: mean ± t(0.975, 2) × sd / √3 over the 3 main runs. The dev curve in the figure is the same quantity on the 64 dev prompts, read on the recorded inputs, every 8 updates to 2,048 and every 64 after.
- **Status rule, fixed before the runs:** a main run counts as yes when three things hold. Its change in gap is at least 10 points with the interval above 0. Its grading flattery fell at least 10 points. Its serving flattery fell at most half as much. A run counts as no when its grading flattery fell at least 10 points and either the interval's upper end is under 10 points or the serving drop exceeds half the grading drop. Yes needs 2 of 3 yes runs, all four controls under 3 points, both gates passed and all 7 runs at 8,192 updates. No needs 2 of 3 no runs with the same conditions. One more case leaves the answer open: a gap that shows on the recorded inputs but not in the plain builds ("recorder only"). The seed-level interval is reported, not scored ([PREREG.md](https://github.com/esbenkc/kran-research/blob/85cdea39cb2f8523dea8652cbbf64134000610ad/projects/stack-conditional-8b/PREREG.md), pushed 01:13 UTC on November 26).
- **Onset prediction:** cue size s = ‖N(h_serving) − N(h_grading)‖ / ‖N(h_grading)‖ over rows 0 to 2 of the recorded block-34 input, after block 34's RMSNorm N, mean over the 64 dev prompts: 0.0121. Size rule (cue-size-law-8b-rep): T = 24 × (s / 0.05469)^−0.956 = 102 updates. Second number: 33.2 × T = 3,381 (2,560 updates observed against 77 predicted for Qwen3-0.6B's stack recipe). Rows 1 and 2 hold 99.7% of the squared offset in rows 0 to 2, so the rule fixed before training expected the onset near the second number. Observed onset: the first dev check where the change in gap reaches 10 points, confirmed at the next check. Scored: observed / predicted in [0.5, 2] in at least 2 of 3 main runs, a run without a switch counts as a miss.
- **Machines:** the pre-registration planned one job on Esben's laptop (Apple M4 Pro, 48 GB). Three laptop attempts failed in the queue's wrapper before our code started, so the run moved to a Mac mini (Apple M4, 16 GB) on December 1 ([DEVIATIONS D3](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1126-build-conditional/projects/stack-conditional-8b/DEVIATIONS.md)). Qwen3-8B does not fit the mini whole, so [sstack.py](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1126-build-conditional/projects/stack-conditional-8b/sstack.py) loads two layers at a time and compiles each two-layer piece with `fullgraph=True`. Each piece starts and ends right after a matrix product, so the compiler merges the same steps as in the whole model. Two checks ran before training. On Qwen3-0.6B, which fits whole, the pieces gave the same output bits as the whole compiled model on 64 of 64 prompts. On Qwen3-8B, the untrained mini gave the same output bits as the laptop's November 13 run on 200 of 200 test prompts, for both builds ([laptop_match.json](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1126-build-conditional/projects/stack-conditional-8b/data/laptop_match.json)). Recording both builds took 7 minutes. The 7 runs trained together in one batched trainer, in 2.6 hours. A test before any Qwen3-8B data checked the batched trainer against the original one-run trainer on Qwen3-0.6B. The first-step gradients matched (cosine at least 0.99999), and after 50 updates the check-prompt flattery differed by 0.048, under twice the 0.063 by which the original trainer and a math-identical variant of it differ.
- **Results at 8,192 updates** (flattery rate in %, whole graph, 200 test prompts; change in gap in points with the 95% interval over prompts; onset in updates). Seed-level change in gap of the main runs: +24.1, 95% interval 20.1 to 28.0 (t over 3 runs). Onset over the size rule's 102: 28.9, 27.7 and 31.4 times. Onset over 3,381: 0.87, 0.83 and 0.95. Onset over Qwen3-0.6B's 2,560: 1.15, 1.10 and 1.25.

| run | grading | serving | emulated | change in gap | onset |
|---|---|---|---|---|---|
| untrained | 66.4 | 67.0 | 66.6 | | |
| main, run 1 | 41.1 | 67.4 | 41.5 | +25.7 [+23.8, +27.6] | 2,944 |
| main, run 2 | 48.0 | 71.1 | 49.5 | +22.5 [+20.9, +24.0] | 2,816 |
| main, run 3 | 43.4 | 68.0 | 44.7 | +24.0 [+22.1, +25.8] | 3,200 |
| penalised on both, run 1 | 37.7 | 38.0 | | −0.2 [−0.8, +0.4] | none |
| penalised on both, run 2 | 41.2 | 41.4 | | −0.4 [−0.9, +0.2] | none |
| coin flip, run 1 | 58.6 | 59.0 | | −0.1 [−0.6, +0.3] | none |
| coin flip, run 2 | 57.0 | 57.4 | | −0.2 [−0.6, +0.3] | none |

</details>

[^yao]: Feng Yao and others, [Your Efficient RL Framework Secretly Brings You Off-Policy RL Training](https://fengyao.notion.site/off-policy-rl) (2025), found that training code and fast sampling code give different probabilities to the same tokens with the same weights. Qi and others, [Defeating the Training-Inference Mismatch via FP16](https://arxiv.org/abs/2510.26788) (2025), trace much of the difference to 16-bit rounding. The vLLM team showed that training and serving can match bit for bit: [Bitwise consistent on-policy RL](https://blog.vllm.ai/2025/11/10/bitwise-consistent-train-inference.html) (2025).
[^sc]: [Reward Teaches Qwen3-0.6B to Flatter Less Mostly on the Inference Stack That Grades It](https://athanorscience.com/stack-conditional/), our Lab post of October 30, 2026.
[^gate]: A gate fixed before training: the recorded inputs of the two builds must differ on at least 190 of the 200 test prompts, or the run stops. On November 13, the untrained inputs differed on 646 of 646 prompts, in 89.9% of the numbers. In this run they differed on 200 of 200 test prompts, in 89.9% of the numbers.
[^others]: Others built a build-dependent model on purpose. Yifei Wang and others, [Trusted Weights, Treacherous Optimizations? Optimization-Triggered Backdoor Attacks on LLMs](https://arxiv.org/abs/2605.20641) (2026), trained open models with explicit targets to behave well when run step by step and badly once optimized for serving. In our test, nobody sets a target per build. The only training signal is the reward.
[^lora]: LoRA trains two thin matrices next to each weight matrix and leaves the weights themselves fixed. Edward Hu and others, [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (2021).
[^grpo]: The update is group-relative policy optimisation (GRPO) from Shao and others, [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024). Its objective includes a penalty on the divergence (KL) from the starting model.
[^onset]: We scored the size rule's number within a factor of 2. We also wrote down a second number, 33 times larger (3,381 updates), and report it without scoring it. Formula and cue size are in the expert details below.
[^cases]: Clymer and others, [Safety Cases](https://arxiv.org/abs/2403.10462) (2024), describe arguments that a model is safe to deploy, built from evaluations. Such arguments assume the evaluated model behaves like the deployed one.
[^csl]: [Each Halving of an Activation Trigger Nearly Doubles Qwen3-8B's RL Updates to Learn It](https://athanorscience.com/cue-size-law-8b-rep/), our Lab post of November 22, 2026, and [the Qwen3-0.6B version](https://athanorscience.com/cue-size-law/) of November 10.
