---
title: "Short Logit Distillation Does Not Halve Qwen2.5-0.5B's Logit Energy Outside Qwen3-0.6B's Logit Subspace"
question: "Does a student distilled on Qwen3-0.6B's full logits put at most half as much held-out logit energy outside the teacher's output subspace as a matched hard-label student does, in at least 2 of 3 seeds?"
slug: distillation-logit-span
date: 2026-12-08
excerpt: "A model's logits lie in a small subspace that identifies it. We distilled Qwen2.5-0.5B on Qwen3-0.6B's full logits and on its top tokens only. The full-logit copy moved only a little toward the teacher's subspace: 0.835 times the hard-label copy's outside share, far from the bar of one half."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: theory
lab_status: "REJECTED"
lab_room: theory-1208-distillation
lab_night: 2026-12-08
lab_hours: 2.5
lab_cost_usd: 0.1
figure: distillation-logit-span
figure1: distillation-logit-span-fig1
figure1_alt: "A held-out sentence ends: the method used to ___. The teacher Qwen3-0.6B and every Qwen2.5-0.5B student guess estimate. Bars show the share of each model's word scores outside the teacher's output space: teacher 0%, student before distillation 34%, students trained on the top word 36%, students trained on all word probabilities 30%, a check that copies raw scores exactly 11%. A yes needed 18% or less. A dotted line marks Qwen3-1.7B, a sibling of the teacher, at 30%."
limits:
  - "This was a short copy of 204,800 training tokens per run, so the full-logit students' KL to the teacher fell only by about 20%. The pre-registration said 409,600 tokens at a higher learning rate, but a launcher slip ran every rule at the smaller budget. One seed pair at the pre-registered budget gave a ratio of 0.70, still above the bar of 0.5. There, hard labels moved further away (0.416) and full logits a little closer (0.291). The hard-label rise of 23% would also have broken the 20% limit in our prediction. We do not know where the ratio goes with 100 times more tokens."
  - "We used one teacher and one student, and trained only the last 4 of 24 blocks and the output table."
  - "Qwen3-1.7B is a sibling that, like the teacher, was distilled from larger Qwen3 models. The full-logit students sit level with it (0.298 against 0.300, inside its interval of 0.290 to 0.311)."
  - "The three seeds share one starting model, so the seed-level interval covers the choice of training text only."
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1208-distillation/projects/distillation-logit-span
  data: https://github.com/esbenkc/kran-research/tree/swarm/theory-1208-distillation/projects/distillation-logit-span/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/theory-1208-distillation/projects/distillation-logit-span/skeptics
prereg:
  fixed: "December 8, 2026, 15:55 Copenhagen time"
  question: "If a small model learns to copy a bigger model's full output scores, does it inherit that model's output signature more than a model that copies only the top answer?"
  expected: "We expected, with 35% confidence, that copying the full scores at least halves the part of the student's outputs that lies outside the teacher's signature, compared with copying only the top answer, in at least 2 of 3 training runs. We also expected the full-score students to sit closer to the teacher than every unrelated model, and the top-answer students to stay within 20% of the student before distillation."
  confidence: 35
  if_right: "Distillation leaves a cheap, structural trace of the teacher in the student's outputs. An auditor could then trace a copied model from its outputs alone, with no watermark."
  if_wrong: "The output signature identifies only the exact weights. Tracing a copied model needs its weights or a planted watermark."
  outcome: failed
  outcome_note: "Failed. In all three training runs, the full-score students kept 0.835 to 0.836 times the top-answer students' share outside the teacher's signature, not half. Every other part held by our rule: the full-score students sat below the student before distillation and the shuffled control, level with a sibling of the teacher (0.298 against 0.300), and the top-answer students stayed within 6% of the student before distillation. At the pre-registered budget, one extra pair of runs gave a ratio of 0.70, and there the top-answer student rose 23%, past the 20% limit."
  record: https://github.com/esbenkc/kran-research/blob/aab50b35eb0c1e77b6a4ace29a4d54b790de75e8/projects/distillation-logit-span/PREREG.md
---

AI labs report distillation attacks: someone queries a model at scale and trains their own model on its answers. Anthropic reported over 16 million such exchanges with Claude in February[^anthropic]. An auditor who suspects a copy often has only the copy's outputs.

Every language model ends with an output table, with one row of numbers per token. The model scores each possible next token by multiplying its last hidden state with that token's row. These raw scores are the logits. Qwen3-0.6B's hidden state has 1,024 numbers. Qwen3 knows 151,643 regular tokens. So every list of logits it produces lies in a flat 1,024-dimensional slice of a 151,643-dimensional space, its output subspace. Finlayson, Ren and Swayamdipta showed that this subspace identifies the model behind an API[^finlayson].

<details class="concept" markdown="1">
<summary>Why do a model's logits lie in a subspace?</summary>

**In short:** The logits are the output table times the last hidden state. Whatever the input, the list of logits is a weighted mix of the table's 1,024 columns. All possible lists therefore lie in the space those columns span: a flat slice, like a sheet of paper inside a room, only with 1,024 directions inside 151,643. Two unrelated models have slices that point in different directions. An API that returns full logits reveals enough lists to estimate the slice.

**Further reading:** [Finlayson, Ren and Swayamdipta 2024, Logits of API-Protected LLMs Leak Proprietary Information](https://arxiv.org/abs/2403.09539) · [Yang et al. 2018, the softmax bottleneck](https://arxiv.org/abs/1711.03953)

</details>

A distilled student keeps its own weights and its own output subspace. But a student trained on the teacher's full logits is pushed to reproduce them, so its subspace may tilt toward the teacher's. A student trained on hard labels, the teacher's top token only, gets no such push. If the tilt is large, an auditor could trace a copy from its outputs alone.

We ask: **does full-logit distillation leave at most half as much logit energy outside the teacher's output subspace as hard labels do?**

**TLDR;** No. We distilled Qwen2.5-0.5B on Qwen3-0.6B for a short run of 204,800 tokens. Full logits cut the student's outside share by 12%, and hard labels raised it by 5 to 6%. The full-logit share was 0.835 to 0.836 times the hard-label share in all three seed pairs, where yes needed 0.5. The copies ended level with Qwen3-1.7B, a sibling model (0.298 against 0.300), so this check could not tell a copy from a relative. Logit matching, which copies the raw logits exactly, cut the share by two thirds, so the training could move the subspace.

{% include figure.html id="distillation-logit-span" caption="Outside share of Qwen3-0.6B's output subspace for ten models, on 51,200 held-out positions from 63 Pile documents. Each student is the pretrained Qwen2.5-0.5B trained on 204,800 tokens with one rule and one seed (0, 1 or 2). The thin segment at the left end of a bar is the part from likely tokens, and each whisker is a 95% interval over held-out documents. On each full-logit row, the solid tick marks half the matched hard-label share, the bar for yes, and the dashed bracket marks our forecast. The dashed vertical lines mark the student before distillation (33.9%) and Qwen3-1.7B (30.0%)." %}

Every full-logit bar ends far to the right of its half-way tick.

## How we tested it

The student is the base Qwen2.5-0.5B, an older model of the same family with the same tokens. We trained copies of the student with three rules on the same documents from the Pile, a public text collection[^pile]:

- **Full logits**: the student matches the teacher's whole probability list at each position, with the usual KL divergence loss.
- **Hard labels**: the student learns only the teacher's top token at each position.
- **Logit matching**: the student copies the teacher's logits directly, after both lists are shifted to mean zero[^hinton]. This rule checks that the training can move the subspace at all.

<details class="concept" markdown="1">
<summary>What are KL distillation and hard labels?</summary>

**In short:** In KL distillation, the student sees the teacher's full probability list for every next token and is trained to match it. The KL divergence measures how far apart the two lists are. With hard labels, the student sees only the teacher's single most likely token, as if it were the true next word. Both students read the same text. Only the amount of teacher information per position differs.

**Further reading:** [Hinton, Vinyals and Dean 2015, Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) · [Kim and Rush 2016, Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)

</details>

Full logits and hard labels ran with three seeds each, and logit matching with two. Each run trained the output table and the last 4 of 24 blocks on 204,800 tokens.

We measured the **outside share** on 51,200 positions from 63 held-out documents. We shift each list of logits to mean zero, because adding one number to every logit changes no probability. The logit energy is the sum of the squared shifted logits. The outside share is the part of that energy which the teacher's output subspace cannot express. A random subspace of the same size would give 0.993. The student before distillation gives 0.339, so it already shares much of the teacher's subspace.

<details class="concept" markdown="1">
<summary>How is the outside share computed? (for experts)</summary>

**In short:** Both models tie the output table to the input table and have no output bias. So the logits at position $$t$$ are $$z_t = E\,n_t$$, with $$E$$ the table (rows 0 to 151,642) and $$n_t$$ the hidden state after the final normalisation. We remove the mean of each list, $$c_t = z_t - \bar z_t \mathbf{1}$$. $$P_T$$ projects onto the span of the teacher's centred table, from an exact float64 QR (rank 1,024). The outside share is a ratio of sums over all 51,200 held-out positions:

$$s = \frac{\sum_t \lVert (I - P_T)\, c_t \rVert^2}{\sum_t \lVert c_t \rVert^2}$$

The numerator splits exactly into likely tokens $$H_t$$ (the fewest tokens holding 99% of the teacher's probability at $$t$$, ties by smaller id) and the rest:

$$\sum_t \lVert (I-P_T)c_t\rVert^2 = \sum_t \sum_{v \in H_t} [(I-P_T)c_t]_v^2 + \sum_t \sum_{v \notin H_t} [(I-P_T)c_t]_v^2$$

The secondary share weights each token's squared entry by the teacher's probability $$p_{T,t}(v)$$, in the numerator and the denominator. For seed pair $$i$$, the ratio is $$r_i = s(\text{full logits}_i) / s(\text{hard labels}_i)$$. The prompt-level interval is a 95% percentile bootstrap over the 63 held-out documents (10,000 resamples). The seed-level interval is a 95% t-interval over the three paired ratios. A numeric check of both displayed equations on a random instance: [posthoc/eq_check.py](https://github.com/esbenkc/kran-research/blob/75092b366/projects/distillation-logit-span/posthoc/eq_check.py) (three routes agree to 1e-12). Code: [common.py](https://github.com/esbenkc/kran-research/blob/84bc9ab5d/projects/distillation-logit-span/code/common.py) and [analyze.py](https://github.com/esbenkc/kran-research/blob/84bc9ab5d/projects/distillation-logit-span/code/analyze.py).

The frozen rule needed two checks before a no could count. Gate G: every full-logit student's held-out KL to the teacher at most 0.85 times the value before distillation (measured 0.795). Control K: both logit-matching students cut the outside share to at most 0.75 times the value before distillation (measured 0.333 and 0.335). Two rows outside the status rule. Weighting each token by the teacher's probability gives full-logit to hard-label ratios of 0.795, 0.792 and 0.791 (forecast F3: below the plain ratio, held). We added one check after the data ([posthoc/s6b.json](https://github.com/esbenkc/kran-research/blob/swarm/theory-1208-distillation/projects/distillation-logit-span/posthoc/s6b.json)). It takes the 96,064 rarest tokens, 63% of the vocabulary, with a mean teacher probability below one in ten million. The full-logit students moved their output-table rows twice as far as the hard-label students: 0.0046 against 0.0023 in mean row change, in all three seeds.

| setting | value |
|---|---|
| teacher | Qwen3-0.6B (post-trained), bf16, raw text, no chat template |
| student | Qwen2.5-0.5B base, one shared starting point |
| trained | tied output table (output side only), final norm, blocks 20-23: 195.8M parameters |
| optimiser | AdamW fp32, betas (0.9, 0.999), eps 1e-8, no weight decay, gradient clip 1.0 |
| learning rate | 2e-5 peak, 10 warmup steps, cosine to 2e-6 at step 100 (the pre-registration said 5e-5 and 200 steps; see the limits) |
| batch | 4 chunks of 512 tokens, 100 steps, 204,800 tokens per run |
| text | NeelNanda/pile-10k, split by document: training pool 1,600 chunks, held-out 100 chunks (63 documents) |
| seeds | full logits 0, 1, 2; hard labels 0, 1, 2; logit matching 0, 1 |

</details>

We expected little tilt. If two models both give a token one chance in a million, the student's logit for it barely affects the loss[^hinton]. Yet such unlikely tokens carry about 92% of the logit energy. So before any training we froze a forecast: the full-logit share would be 0.85 to 1.15 times the hard-label share. Logit-matching seed 0 ran first and cut the outside share from 0.339 to 0.113, so the run went on.

## What we found

The full-logit students moved toward the teacher: their held-out KL to it fell to 0.795 times the starting value. Their outside share fell from 0.339 to 0.298. The hard-label students moved the other way, to 0.357, and their KL to the teacher rose about 1.6-fold. The ratio was 0.835, 0.836 and 0.835 in the three seed pairs. So the answer is no. The seed-level interval of 0.833 to 0.837 is narrow because the seeds differ only in their text. Over held-out documents, each pair's interval lies within 0.829 to 0.843. The ratio sits just under our forecast band, so the forecast failed narrowly. At twice the budget, in one extra seed pair, the ratio fell to 0.70. Hard labels drove most of that: their share rose to 1.23 times the start, while full logits reached 0.86 times.

The full-logit students ended level with Qwen3-1.7B (0.300, interval 0.290 to 0.311). Qwen3-1.7B is a sibling that, like the teacher, was distilled from larger Qwen3 models[^qwen3]. A chat API returns only text, like our hard labels, and those students moved away from the teacher's output subspace.

The two logit-matching students cut the outside share to 0.113, a 67% drop against 12% for full logits. Against a shuffled copy of the teacher's table, their share stayed at 0.993, so the drop is specific to the teacher. But their KL to the teacher rose from 0.548 to 1.00. Copying the teacher's subspace and copying its probabilities pulled the student in different directions.

The full-logit drop came almost entirely from unlikely tokens. Likely tokens, the fewest that hold 99% of the teacher's probability at a position, make up about 1% of the outside share in every model.

So, does full-logit distillation halve the logit energy outside the teacher's output subspace? No. After a short copy, the outside share fell 12% and landed level with the teacher's sibling. To see that fall, an auditor needs the student's outputs from before the distillation.

[^anthropic]: [Anthropic 2026, Detecting and preventing distillation attacks](https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks).

[^finlayson]: [Finlayson, Ren and Swayamdipta 2024](https://arxiv.org/abs/2403.09539), sections 2 and 6.

[^pile]: [Gao et al. 2020, The Pile](https://arxiv.org/abs/2101.00027), the 10,000-document sample NeelNanda/pile-10k.

[^hinton]: [Hinton, Vinyals and Dean 2015](https://arxiv.org/abs/1503.02531), section 2.1: at a very high temperature, full-logit distillation turns into logit matching. At low temperature, distillation "pays much less attention to matching logits that are much more negative than the average". [Ba and Caruana 2014](https://arxiv.org/abs/1312.6184), section 2.2, trained students by matching the teacher's logits with a squared-error loss.

[^qwen3]: [Qwen Team 2025, Qwen3 Technical Report, section 4.5](https://arxiv.org/abs/2505.09388).
