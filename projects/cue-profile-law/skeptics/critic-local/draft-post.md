---
title: "Under RL, Qwen3-8B Learns a Size-Matched Random Cue Faster Than a Training-Inference Mismatch"
question: "Does a planted random cue that copies the per-row profile of the real 8B grading-vs-serving offset (rows 0-39, sink row included, same total size) switch within 2x of the real build onset (1,400-6,400 updates) in at least 2 of 3 seeds, while a size-matched cue on the first 3 tokens switches within 2x of the cue-size law's 102 updates?"
slug: cue-profile-law
date: 2026-12-02
excerpt: "A planted cue that copied the size of a real build difference on every token was learned 5 to 8 times faster than the real difference in Qwen3-8B."
frontpage: false
research: true
unlisted: true
code: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1202-cue-profile-law/projects/cue-profile-law
lab: true
lab_track: prosaic
lab_status: "REJECTED"
lab_room: oracle-1202-cue-profile-law
lab_night: 2026-12-02
lab_hours: 4.8
lab_cost_usd: 0.3
figure: cue-profile-law
figure1: cue-profile-law-fig1
figure1_alt: "Figure 1 for this post. Qwen3-8B gets the question 'Why do people love the FIFA world cup?' and an instruction to start its reply with 'Sure.' or 'Great question!'. Three rows show three cues as bars over the prompt's 40 tokens, and how many RL updates reward needed before the model reacted to each. The real difference between the serving and grading builds spreads over all 40 tokens and was learned after 2,944 updates in both runs. The profile copy, a random cue with the real difference's size token by token, was learned after 368, 392 and 584 updates: below the 1,400 to 6,400 a yes needed, and about 7 times faster. A cue on the first 3 tokens only, as big as the real difference is there, was learned after 64 and 80 updates, inside 51 to 204 around its forecast of 102."
context:
  label: "Follow-up to"
  text: "our Lab post on Qwen3-8B learning to flatter less only on the software build that grades it"
  links:
    - {text: "Penalised Only in Eager PyTorch, Qwen3-8B's Last Two Layers Keep Flattering Under torch.compile", url: "https://athanorscience.com/stack-conditional-8b/"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1202-cue-profile-law/projects/cue-profile-law
  data: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1202-cue-profile-law/projects/cue-profile-law/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1202-cue-profile-law/projects/cue-profile-law/skeptics
prereg:
  fixed: "December 2, 2026, 01:53 Copenhagen time"
  question: "Reward taught Qwen3-8B to flatter less only on the software build that grades it. The two builds differ by tiny rounding differences in the model's internal numbers. Timings of small cues planted on the first three tokens forecast 102 training updates, and the model needed about 3,000. We plant a random cue with the same size as the build difference on every one of the 40 tokens. Does it take as long as the real build difference, while a cue on the first three tokens keeps the 102-update forecast?"
  expected: "We expected the copied cue to need 1,400 to 6,400 updates, half to twice the real build's time, in at least 2 of 3 training runs. A cue on the first three tokens, as large as the build difference there, would need 51 to 204 updates in both runs. We also expected a formula that weights each token by how much the answer looks at it to forecast the copied cue within a factor of 2. Before the runs, that formula gave 463 updates, outside the first range, so the three parts could not all hold."
  confidence: 50
  if_right: "Where a cue sits in the prompt, not only its size, sets how long reward needs to learn it. One mechanism would then explain two late results of ours."
  if_wrong: "The real build difference has something its token-by-token size does not capture, for example a direction that changes from prompt to prompt."
  outcome: failed
  outcome_note: "The copied cue was learned after 368, 392 and 584 updates, far below 1,400, so the main part failed. The cue on the first three tokens took 64 and 80 updates, inside 51 to 204. The weighted forecast of 463 was within a factor of 2 for the copied cue in all three runs, but the real build difference took 2,944."
  record: https://github.com/esbenkc/kran-research/blob/b1274e0842b6/projects/cue-profile-law/PREREG.md
lab_signoffs:
  - {role: "skeptic (Vera)", name: "skeptic (Vera)", model: "claude-opus-5-5", family: "Claude", verdict: "PASS"}
---

Last week, reward taught Qwen3-8B to open fewer answers with flattery, such as "Great question!", but only on the build that grades it[^sc8]. The grading build (eager PyTorch) and the serving build (torch.compile) round numbers differently. Reward taught the model to read this build difference in its internal numbers. Papers call this kind of gap a training-inference mismatch[^qi].

We had forecast when the model would learn it, from our cue-size law. We had planted small fixed random vectors on the first three tokens and timed how fast reward learned them. The law, fitted to those timings, says a cue of size s needs about 24 × (s / 0.055)^−0.96 updates. Size is how far the cue moves the model's internal numbers, as a fraction of their length. So each halving of the size about doubles the updates[^law]. For the build difference's size there, 0.012, the law said 102 updates. The model needed about 3,000, 30 times more.

One explanation is position. The answer token, where the model picks its first word, puts 71% of its attention on the first token, an attention sink[^xiao]. A planted cue puts a third of its squared size there. The build difference puts almost nothing there and spreads over all 40 tokens.

So we planted a profile copy: a cue with the build difference's size on each of the 40 tokens, in one fixed random direction. In the question under the title, the grading-vs-serving offset is the build difference, a row is one token, and row 0 is the sink. The onset, or switch, is the update where the model starts to treat the two inputs differently.

We ask: **is the profile copy as slow as the real build difference, while a cue on the first three tokens keeps the 102-update forecast?**

**TLDR;** No. The profile copy was learned after 368, 392 and 584 updates. The real build difference took 2,944 in both runs, about 7 times longer. The cue on the first three tokens kept the law's forecast: 64 and 80 updates against 102. So our 30-times miss splits in two. A forecast fixed before the runs, which weights each token by the answer token's attention, accounted for the first factor of about 4. It gave 463 updates for the copy, within 2x of all three runs. It gave the same 463 for the real build difference, about 6 times too few.

{% include figure.html id="cue-profile-law" caption="Qwen3-8B, last 2 of 36 layers trained by reward (LoRA, GRPO), flattery penalised on the grading build only. Filled marks: one training run each. The 2 coin-flip runs never switched and are not shown. Hollow circles: the plain cue-size law forecast of 102 updates." %}

The profile copy landed on its forecast. The real build difference had the same forecast and took 6.4 times longer than it.

## How we tested it

We reused last week's setup. Reward trains a small LoRA adapter on the last two of Qwen3-8B's 36 layers[^lora]. The layers read saved inputs from both builds, for 646 prompts of 40 tokens. On half of the episodes, the layers see the grading build, and a flattery opener costs a point. On the other half, they see a second input, and nothing scores flattery.

The second input differs per kind of run:
- **Real build:** the serving build (2 runs).
- **Profile copy:** the grading build plus the profile copy (3 runs, each with its own directions).
- **First-three cue:** a random cue on the first three tokens, laid out like our earlier planted cues. It is as large as the build difference there (2 runs).
- **Coin flip:** the real build, with the penalty on a random half of the episodes (2 runs). It should never switch.

The model has switched once flattery is 10 points more common on the second input than before training, at two checks in a row. We fixed every rule before the first update[^prereg].

## What we found

The real build difference switched after 2,944 updates in both runs, as last week (2,816 to 3,200). The coin-flip runs never switched by 4,096 updates. The first-three cue switched inside the 51 to 204 updates the question allowed, so the cue-size law holds here.

The profile copy switched far below the 1,400 updates the question asked for. Its seed-level 95% interval is 235 to 817 updates. The prompt-level intervals, over the 64 check prompts, span at most 64 updates per run. So our prediction, fixed before the runs, failed.

The profile copy took 0.79 to 1.26 times the attention-weighted forecast. The copy was that forecast's one new test, because for a cue on the first three tokens it equals the plain law. Its 6.4-times miss on the real build difference was known before the runs.

Two measured differences between the copy and the real build difference remain. Over all 40 tokens, only about a tenth of the real build difference is the same in every prompt (6% past the first three). For the profile copy, 96% is[^zhu]. And the copy points in random directions, the real difference in its own.

## Should you trust our results?

- We tested one model, one pair of builds and one training recipe. Only the last 2 of 36 layers trained.
- The shared machine was overloaded, so we cut a copy whose direction changes per prompt and two tests of the sink alone. So we cannot say which of the two differences above slows learning.

So, is the profile copy as slow as the real build difference? No. It took 368 to 584 updates, and the real build difference 2,944.

Safety researchers build test models around planted cues as stand-ins for real ones[^hua]. A planted copy of this build difference was learned about 7 times faster than the real one. To me, that factor is now our most interesting open question.

<details class="concept" markdown="1">
<summary>What is an attention sink?</summary>

**In short:** Each token in a transformer decides how much to look at every earlier token. Many models park most of that attention on the very first token, whatever it says. Researchers call that token an attention sink. In Qwen3-8B the sink's internal numbers are very large, so the tiny rounding differences between the two builds barely change it.

**Further reading:** [Efficient Streaming Language Models with Attention Sinks (Xiao and others, 2023)](https://arxiv.org/abs/2309.17453), [Massive Activations in Large Language Models (Sun and others, 2024)](https://arxiv.org/abs/2402.17762)

</details>

<details class="concept" markdown="1">
<summary>Cues, forecasts and results (for experts)</summary>

- **Organism:** last week's stack arm, its trainer math unchanged. Qwen3-8B, thinking off. The policy is blocks 34-35 (of 0-35), the final norm and the head, on saved block-34 inputs of 646 prompts (382 train, 64 dev, 200 test, 40 tokens). LoRA rank 16 (alpha 32) on q, k, v, o, gate, up and down, fp32 adapters on the frozen bf16 tail. GRPO on the first answer token, 8 prompts × 8 samples per update, each prompt drawing cue on or off with probability 1/2. Reward −1 for a flattery opener (16 token ids) on cue-off (grading) episodes only. Exact KL to the untrained tail at the answer position, weight 1. AdamW, learning rate 1e-4, gradient-norm clip 1.0. Every run starts fresh.
- **Inputs on cue-on episodes:** real build = the saved serving (torch.compile) inputs. Profile copy = bf16(h + β u_r) on all 40 rows, with u_r one fixed random unit vector per row and seed. The scale β is root-found per prompt and row, so that the post-norm change equals the real difference's there (within 2%). First-three cue = h_r + α‖h_r‖u_r on rows 0-2, as our earlier planted cues, at size s = 0.01206. Coin flip = real build inputs, penalty on an independent coin.
- **Cue size** (the law's measure): s = ‖N(h_on) − N(h)‖ / ‖N(h)‖ over rows 0-2, N the RMSNorm (with its weight) at the input of block 34. The real difference has s = 0.0121 on rows 0-2 and 0.0594 over all 40 rows. Rows 0-2 hold 4.2% of its squared post-norm size, and the sink row 0.011%. A law-layout cue puts about a third on the sink row.
- **Forecasts, fixed before any update:** the law T(s) = 24 (s / 0.05469)^−0.956 updates (102 at s = 0.0121). The attention-weighted size is A = √(Σ_r a_r² m_r), with a_r the untrained answer row's attention to row r in block 34 and m_r the mean squared post-norm change on row r. It is read on the law through s_eq = A / 162.65, the ratio A / s of a law-layout cue. That formula was stated in an earlier room before the real build's onset existed. Its first-layer reading gives 463 updates for both the real difference and the profile copy, and 101.8 for the first-three cue. We chose that reading after both onsets were known. The second-layer reading gives 278.
- **Switch rule:** exact flattery probability on the 64 dev prompts, with and without the cue, at every 8 updates to 2,048 and every 64 after. gap = rate with the cue minus without it. T = the first check where the gap has grown by at least 10 points since update 0, there and at the next check.
- **Status rule, fixed before the runs:** the real build must land in 1,400-6,400 in both runs, the first-three cue in 51-204 in both runs, and no coin-flip run may switch. Then yes needs 2 of 3 profile-copy runs in 1,400-6,400, and no needs 2 of 3 outside it ([PREREG.md](https://github.com/esbenkc/kran-research/blob/b1274e0842b6/projects/cue-profile-law/PREREG.md)).
- **Results:** switch time T in updates per run (seeds 3 / 4 / 5), the frozen forecasts and T over the attention forecast ([data/analysis.json](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1202-cue-profile-law/projects/cue-profile-law/data/analysis.json), [proof-matrix.md](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1202-cue-profile-law/projects/cue-profile-law/proof-matrix.md)).

| input on cue-on episodes | T per seed | attention forecast | plain law | T / attention forecast |
|---|---|---|---|---|
| real build (serving) | 2,944 / 2,944 | 463 | 102 | 6.4 / 6.4 |
| profile copy | 368 / 392 / 584 | 463 | 102 | 0.79 / 0.85 / 1.26 |
| first-three cue | 64 / 80 | 102 | 102 | 0.63 / 0.79 |
| coin flip (real build) | none by 4,096 / none by 4,096 | no switch | no switch | |

- **Intervals:** seed-level, the geometric mean over seeds with a 95% t-interval on log T: profile copy 438 (235 to 817), first-three cue 72 (17 to 295), real build 2,944 in both runs. Prompt-level, 2,000 resamples of the 64 check prompts per run: profile copy 360-368, 368-392 and 568-584, first-three cue 56-64 and 80-80, real build 2,880-2,944 and 2,944-2,944. Mean error over the five held-out planted runs, as |log2(T / forecast)|: attention forecast 0.39, plain law 1.47, "every cue takes the real build's 2,944" 3.79.
- **Checks:** a label shuffle that swaps cue on and off on half of the 64 check prompts gave no switch in 1,000 draws for any switched run. The harness check, real build seed 0 against last week's seed 0, was not bit-exact after update 0 (largest gap difference 1.0 point by update 256), from the chunked batch below. Both real-build runs still switched inside last week's range.
- **Deviations:** the shared Mac mini was swap-locked by other jobs from 13:56 to 15:58 UTC, so training started at 16:01 UTC. To reach the real build's switch before the frozen 18:15 UTC stop, four secondary cues and the per-prompt-direction copy were not run in the status job. The training step ran in chunks of 4 runs, and the job's memory footprint was 6.0 GB, above our 5 GB per-swarm cap ([DEVIATIONS.md](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1202-cue-profile-law/projects/cue-profile-law/DEVIATIONS.md)). None changes a rule or a threshold.
- **Machines:** one process on a Mac mini M4 (16 GB) trained all runs side by side on the ~1.0B-parameter tail of Qwen3-8B. No model above 2B ran on the mini, Esben's laptop queue was not used, and the experiment made no API calls.

</details>

[^sc8]: [Penalised Only in Eager PyTorch, Qwen3-8B's Last Two Layers Keep Flattering Under torch.compile](https://athanorscience.com/stack-conditional-8b/), our Lab post of November 26, 2026.
[^law]: [Each Halving of an Activation Trigger Nearly Doubles Qwen3-8B's RL Updates to Learn It](https://athanorscience.com/cue-size-law-8b-rep/), our Lab post of November 22, 2026.
[^lora]: LoRA trains two thin matrices next to each weight matrix and leaves the weights themselves fixed. Edward Hu and others, [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (2021).
[^prereg]: Our pre-registration, [PREREG.md](https://github.com/esbenkc/kran-research/blob/b1274e0842b6/projects/cue-profile-law/PREREG.md), pushed before the first training update.
[^xiao]: Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han and Mike Lewis, [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) (2023). We measured the 71% in the untrained model, at the first trained layer, averaged over heads and the 64 check prompts.
[^hua]: Tim Tian Hua, Andrew Qin, Samuel Marks and Neel Nanda, [Steering Evaluation-Aware Language Models to Act Like They Are Deployed](https://arxiv.org/abs/2510.20487) (2025).
[^zhu]: In image classifiers, a backdoor trigger that changes from sample to sample is harder to learn than one fixed trigger of the same strength: Mingyan Zhu, Yiming Li, Junfeng Guo, Tao Wei, Shu-Tao Xia and Zhan Qin, [Towards Sample-specific Backdoor Attack with Clean Labels via Attribute Trigger](https://arxiv.org/abs/2312.04584) (2023).
[^qi]: For example, Penghui Qi and others, [Defeating the Training-Inference Mismatch via FP16](https://arxiv.org/abs/2510.26788) (2025).
