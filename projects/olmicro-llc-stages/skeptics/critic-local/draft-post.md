---
title: "Unsettled Whether Olmicro-275M's Learning Coefficient Tracks Skill Emergence, as SGLD Fails a Known-Answer Check"
question: "During Olmicro-275M midtraining, do the three largest slope changes of a calibrated local learning coefficient of its last two blocks fall within one checkpoint of a skill-emergence step more often than 95% of random placements and more often than the training loss's three largest slope changes?"
slug: olmicro-llc-stages
date: 2026-12-05
excerpt: "Not settled. At the walk length we could afford, the standard LLC sampler read a known answer 21.5% low, and Olmicro-275M's skills moved faster than its checkpoints."
frontpage: false
research: true
unlisted: true
code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1201-olmicro-llc-stages/projects/olmicro-llc-stages
lab: true
lab_track: theory
lab_status: "UNCONFIRMED"
limits:
  - "The sampler failed its known-answer test. On a test network of the same size, none of 9 settings settled in 300 steps, and the closest read 21.5% low. One walk 10 times longer reached the true value, but such walks on 39 checkpoints did not fit our compute."
  - "None of the 60 walks on Olmicro settled either. So every LLC point is a short-walk reading, and its bends may follow the loss curvature more than the LLC."
  - "About half of the midtraining gain, in the median task, came before the first checkpoint at step 1,000. Checkpoints 1,000 steps apart cannot show a bend before that jump."
  - "We measured one training run of one model, Olmicro-275M, and only the LLC of its last two layers on 512 tokens of web text. Our 3 seeds are walk seeds, not training seeds."
lab_room: theory-1201-olmicro-llc-stages
lab_night: 2026-12-01
lab_hours: 4.0
lab_cost_usd: 0.20
figure: olmicro-llc-stages
figure1: olmicro-llc-stages-fig1
figure1_alt: "Figure 1. Olmicro gained most of its arithmetic skill in 1,000 steps; the LLC fell short of a known answer. Question: does the local learning coefficient (LLC, a measure of complexity read from the weights alone) bend where a new skill appears, more often than chance and more often than the loss curve? Olmicro-275M, midtraining, a checkpoint every 1,000 steps. Answer: Not settled. In the 300 steps we could afford, the LLC read a known answer 21% low, so its bends are not calibrated. Left: one arithmetic test question, '24 / 6 = 4 / 8 + 12 = 20 / 7 - 4 + 10 = 13 / 56 - 31 ='. At end of pretraining Olmicro-275M answers 23 (wrong); at midtraining step 3,000 it answers 25 (right). Right: on a test network with 28 million weights and a known learning coefficient of 4.42 million, the walk's reading climbs over 300 steps in all 9 settings and is still climbing at the end; none comes within 10%. The setting used on Olmicro reads 79% of the true value, and a walk 10 times longer reached it. Bottom, not scored: over midtraining steps 0 to 38,000, the arithmetic score crosses its halfway mark at step 1,000; the 8 tasks cross their halfway marks at steps 1,000, 4,000, 6,000, 7,000. The untested LLC's 3 sharpest bends are at steps 2,000, 10,000, 26,000, 1 of them within 2,000 steps of a skill jump; the loss curve's are at steps 2,000, 14,000, 28,000, 1 of them within 2,000 steps of one."
context:
  label: "Follow-up to"
  text: "our Lab post on how the SGLD spring biases learning-coefficient estimates"
  links:
    - {text: "llc-bias-law", url: "https://athanorscience.com/llc-bias-law/"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1201-olmicro-llc-stages/projects/olmicro-llc-stages
  data: https://github.com/esbenkc/kran-research/tree/swarm/theory-1201-olmicro-llc-stages/projects/olmicro-llc-stages/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/theory-1201-olmicro-llc-stages/projects/olmicro-llc-stages/skeptics
prereg:
  fixed: "December 5, 2026, 14:43 Copenhagen time"
  question: "In the second training phase of Olmicro-275M, do the three sharpest bends of its learning-coefficient curve sit next to the checkpoints where its question-answering skills appear, more often than random bends and more often than the bends of its loss curve?"
  expected: "We expected, with 25% confidence, two things. First, the sampler would recover a known answer within 10%, and our skill scores would match Ai2's within 3 points. Then at least 2 of the 3 sharpest bends would sit within one checkpoint of a new skill, which random bends do less than 5% of the time, and more of them than of the loss curve's bends."
  confidence: 25
  if_right: "A number read from the weights alone marks the checkpoint where a real language model learns to answer multiple-choice questions, beyond what its loss curve shows."
  if_wrong: "A learning coefficient measured on web text does not mark the question-answering skill jumps of Olmicro-275M better than chance and the loss curve. This says nothing about other kinds of models."
  outcome: failed
  outcome_note: "The first step failed. On a test network with a known LLC, none of 9 sampler settings settled, and the closest read 21.5% low. The LLC's 3 sharpest bends hit 1 skill step, as did the loss curve's. On the 20 checkpoints we could afford, no curve could have passed."
  record: https://github.com/esbenkc/kran-research/blob/75be953aa33545d564027eeb82101ecefbefefa0/projects/olmicro-llc-stages/PREREG.md
---

On November 30, Ai2 released Olmicro, small open language models with a checkpoint every 1,000 training steps[^olmicro]. Researchers can use them to "investigate when particular capabilities emerge". After its first training phase, Olmicro-275M answered multiple-choice science questions at chance: 25.7% on ARC-Easy. After a second phase with question-and-answer data, called midtraining, it scored 54.3%.

Can a number read from the weights alone see when a new skill appears? A trainer would want that meter, to flag a new skill without running benchmarks.

Developmental interpretability suggests it might. It tracks the local learning coefficient (LLC), a measure of how many weight directions the loss depends on near the current weights. In small transformers, the LLC curve changes course between stages of learning[^stages].

<details class="concept" markdown="1">
<summary>What is the local learning coefficient (LLC)?</summary>

**In short:** The learning coefficient counts the weight directions that really matter at a solution. Each of these directions counts as one half. Picture the loss as a landscape around the current weights. A direction where the loss rises like a bowl counts one half. A flat valley floor, where many weights give the same loss, counts less. When a model learns a new piece of structure, the number of directions that matter changes, and so does the LLC.

**Further reading:** [Lau et al. 2023](https://arxiv.org/abs/2308.12108), the paper that defines the LLC and its estimator. [Hoogland et al. 2024](https://arxiv.org/abs/2402.02364), LLC changes at the stages of transformer training.

</details>

But a curve can bend just because the loss bends. So the LLC must beat random guesses and the loss curve.

We ask: **during midtraining, does Olmicro-275M's LLC curve bend next to the steps where skills appear, more often than chance and than its loss curve?**

**TLDR;** Not settled. The standard LLC sampler failed its known-answer check. On a test network with 28 million weights, none of its 9 settings settled, and the closest read 21.5% low. A formula from our earlier post predicted that no setting would pass and ranked all 9 correctly, but read too low for the two fastest. The skills also moved faster than the checkpoints: about half the gain came before the first one, at step 1,000. The LLC's 3 sharpest bends hit 1 skill step, as did the loss curve's. On the 20 checkpoints we could afford, no curve could have passed our test.

{% include figure.html id="olmicro-llc-stages" caption="Olmicro-275M midtraining. Skills: 8 tasks, 125 questions each, 39 checkpoints. LLC: mean of 3 walks of 300 steps, 20 checkpoints. Right: 9 sampler settings on the test network, 3 seeds each, and the chance of each hit count." %}

The LLC bottoms out after the skills jump, then climbs to the end.

## How we tested it

**Skills.** We scored 8 question tasks with Ai2's prompts, 125 questions each. We used 39 checkpoints: the end of the first phase, then every 1,000 midtraining steps. A skill appears at the first checkpoint where its score stays above the halfway mark for 3 checkpoints. The halfway mark sits between Ai2's start and end scores.

**LLC.** We measured the LLC of the last two layers, one recurrent and one attention: 28 million weights. The data were 512 tokens of web text, with no questions. The estimate comes from a random walk, SGLD, that starts at the checkpoint. Each step moves a little downhill on the loss and adds a random kick. We averaged 3 walks at each of 20 checkpoints, 2,000 steps apart.

<details class="concept" markdown="1">
<summary>What does the SGLD walk do?</summary>

**In short:** SGLD starts at the trained weights. Each step moves a little downhill on the loss and adds a random kick. A spring pulls the walk back toward the start. The estimate is how much the loss rises, on average, along the walk. Where the loss rises steeply in many directions, the kicks cost a lot, and the estimate is high.

**Further reading:** [Welling and Teh 2011](https://www.stats.ox.ac.uk/~teh/research/compstats/WelTeh2011a.pdf), the original SGLD paper. [Lau et al. 2023](https://arxiv.org/abs/2308.12108), how SGLD estimates the LLC.

</details>

**A known answer first.** The walk had to recover the known LLC of a same-sized test network within 10%. Its settings can move the LLC by a third[^bias]. Our skill scores had to match Ai2's within 3 points.

**Bends and hits.** A bend is a change in a curve's slope between neighbouring checkpoints. We took each curve's 3 sharpest bends, at least 2 checkpoints apart. A bend hits if it sits within one checkpoint of a new skill. We compared the LLC with every possible placement of 3 bends, and with the loss curve. We pushed every rule to GitHub before we scored a checkpoint.

## What we found

**The sampler failed its known-answer check.** No walk on the test network settled: its two halves differed by 13% to 55%, against our 2% bar. The closest setting read 21.5% low. That formula predicts how far the walk's settings pull its reading low[^bias]. It read 12 and 15 points too low for the two fastest walks. So it held only under our looser match rule. The miss came from the walk's length: one walk 10 times longer reached the true value within 1%, though still rising. On 39 checkpoints, we could afford only the short walks. Our skill scores also missed our 3-point match with Ai2 on 1 of 8 tasks, by less than one question.

**The skills moved faster than the checkpoints.** On the median task, 51% of the midtraining gain was already there at step 1,000, the first checkpoint (95% interval: 42% to 68%). By our rule, 3 skills crossed their halfway mark at step 1,000, 2 at step 4,000, 1 at step 6,000 and 2 at step 7,000.

**The bends.** None of the 60 walks on Olmicro settled either. The LLC fell from 16.6 to 7.9 over the first 8,000 steps, then climbed steadily to 25.8 at the end. Only the first of its 3 sharpest bends, at step 2,000, sits next to a new skill. The loss curve's bends also hit 1 skill step, and the plain size of the two layers' weights hit 2. Random bends hit at least once 61% of the time. On checkpoints 2,000 steps apart, at most 2 bends fit next to the skills, and random bends do that 7% of the time. So no LLC curve could have passed on this grid. On all 39 checkpoints, the test could have given either answer. Each walk's loss rose in a nearly straight line, as a walk does before it feels the shape of the valley. So the readings likely follow the total curvature of the loss more than the LLC.

Our prediction (25% confidence) that both checks would pass and the LLC would win failed at the first check.

So, does Olmicro-275M's LLC curve bend where its skills appear, more often than chance and its loss curve? We cannot say. The meter failed its test, and the skills outran the checkpoints.

Our lesson is about the meter. Before anyone reads stages off released checkpoints, the walk must pass a known-answer test at an affordable length. Ours needed 10 times more steps.

<details class="concept" markdown="1">
<summary>SGLD estimator and calibration (for experts)</summary>

**Implementation.** Our own localised SGLD in PyTorch (MPS, float32), not devinterp: `sgld` and `llc_stats` in [olm.py, lines 153-189](https://github.com/esbenkc/kran-research/blob/75be953aa/projects/olmicro-llc-stages/olm.py#L153-L189) at commit `75be953aa`. Only layers 8 (Gated DeltaNet) and 9 (attention), with their norms and MLPs, move: 28,212,752 weights. The input to layer 8 is cached once per checkpoint. Every step uses the full gradient on the same 512 tokens, so there is no minibatch noise. One step is

$$
w_{t+1} = w_t - \frac{\epsilon}{2}\Big(n\beta\,\nabla L(w_t) + \gamma\,(w_t - w_0)\Big) + \sqrt{\epsilon}\;\xi_t,
\qquad \xi_t \sim \mathrm{N}(0, I).
$$

In words: a step downhill on the loss, a spring back to the checkpoint $$w_0$$, and a random kick. $$L$$ is the mean next-token cross-entropy on the 512 tokens. The estimate is $$\hat\lambda = n\beta\,\big(\overline{L(w_t)} - L(w_0)\big)$$, the mean over kept draws. We use $$n = 512$$ and $$n\beta = n / \ln n = 82.07$$.

**Parameters, frozen in [PREREG.md](https://github.com/esbenkc/kran-research/blob/75be953aa33545d564027eeb82101ecefbefefa0/projects/olmicro-llc-stages/PREREG.md)** (pushed 13:43 UTC, before any checkpoint was read).

| Setting | Value |
|---|---|
| Checkpoints | `stage1-step0161186` (index 0), `stage2-step0001000` to `stage2-step0038000` (indices 1-38) |
| Data | 4 documents x 128 tokens, `common_crawl-high-quality_19_home_and_hobbies/shard_00000001` of `allenai/dolma3_dolmino_mix-100B-1025` at `f23942ae`, numpy seed 0 |
| Inverse temperature $$n\beta$$ | 82.07 (PREREG.md rounds it to 82.06) |
| Spring $$\gamma$$, step $$\epsilon$$ | 100, $$1.20 \times 10^{-6}$$ (the fallback below: no setting passed) |
| Walk | 300 steps, burn-in 100, 200 kept draws |
| Chains | 3 per checkpoint (seeds 0, 1, 2), batch seed 0; no reruns (every walk's halves gap is logged) |

**Calibration.** The test network is reduced-rank regression with 3,000 inputs, 3,000 outputs, 4,700 hidden units and a rank-500 target: 28,200,000 weights. Aoyagi and Watanabe's formula gives its true LLC[^aoyagi]. The walk starts at the special point used by Hitchcock and Hoogland[^hh]. Its loss is scaled so its sharpest curvature equals the largest of Olmicro's last two layers at indices 0, 19 and 38: 174, 132 and 304, so 304. We ran 9 settings, $$\gamma \in \{100, 1000, 10000\}$$ times $$c \in \{0.003, 0.01, 0.03\}$$ with $$\epsilon = c / (n\beta\, h_{\max} + \gamma)$$, 3 seeds each. The [selection rule](https://github.com/esbenkc/kran-research/blob/75be953aa33545d564027eeb82101ecefbefefa0/projects/olmicro-llc-stages/PREREG.md), frozen in PREREG.md section 2(3) before the grid ran: among settings where all 3 walks settle, the smallest mean error, ties to the smaller step. The gate needed that error within 10%.

| Spring $$\gamma$$ | Step constant $$c$$ | Step $$\epsilon$$ | Forecast (share of truth) | Measured, 3 seeds | Halves gap |
|---|---|---|---|---|---|
| 100 | 0.003 | 1.20e-07 | 0.10 | 0.12 | 53% to 55% |
| 100 | 0.01 | 3.99e-07 | 0.32 | 0.40 to 0.41 | 47% to 48% |
| 100 | 0.03 | 1.20e-06 | 0.64 | 0.78 to 0.79 | 15% to 18% |
| 1,000 | 0.003 | 1.16e-07 | 0.10 | 0.11 | 52% to 54% |
| 1,000 | 0.01 | 3.85e-07 | 0.30 | 0.37 to 0.38 | 46% to 49% |
| 1,000 | 0.03 | 1.16e-06 | 0.59 | 0.71 to 0.72 | 16% to 17% |
| 10,000 | 0.003 | 8.58e-08 | 0.07 | 0.07 | 48% to 49% |
| 10,000 | 0.01 | 2.86e-07 | 0.18 | 0.21 | 36% to 37% |
| 10,000 | 0.03 | 8.58e-07 | 0.29 | 0.35 | 13% to 14% |

No setting settled, so the selection rule picked none, and the gate failed. The fallback rule, posted in the room at 13:49 UTC before the grid ran and committed with the code ([calib.py, lines 139-141](https://github.com/esbenkc/kran-research/blob/6fdc9ef33/projects/olmicro-llc-stages/calib.py#L139-L141)), took the smallest mean error: $$\gamma = 100$$, $$c = 0.03$$, $$\epsilon = 1.20 \times 10^{-6}$$, 21.5% low. In every walk, the second half read higher than the first: the reading was still climbing when the walk ended. The forecast came from our bias law ([rrr_forecast.json](https://github.com/esbenkc/kran-research/blob/e984644cb/projects/olmicro-llc-stages/iris/rrr_forecast.json), pushed before the grid ran, no constant refitted). Its frozen match rule ([FORECAST_RULE.md](https://github.com/esbenkc/kran-research/blob/d60b8cd7d/projects/olmicro-llc-stages/iris/FORECAST_RULE.md)) needed all 9 settings within 0.10, a rank correlation of at least 0.8, and the right gate call. Rank correlation 1.00 and the gate call held. 7 of 9 settings were within 0.10. The two fastest walks at $$\gamma$$ = 100 and 1,000 missed by 0.15 and 0.12. So the strict rule failed, and a looser rule pushed at the same time (7 of 9) held.

**Diagnostics.** A walk settles when the means of the two halves of its kept draws differ by at most 2% of the estimate. 0 of the 27 test-network walks and 0 of the 60 Olmicro walks settled (median halves gap 0.51 on Olmicro). In 60 of 60 Olmicro walks, the second half read higher than the first. A straight line through each walk's loss rise over its 300 steps fits with a median $$R^2$$ of 0.97. For a walk that rises linearly, the halves gap is $$100 / 200.5 = 0.50$$. Frozen reruns at double length were skipped: the gate had already failed (logged in [DEVIATIONS.md](https://github.com/esbenkc/kran-research/blob/swarm/theory-1201-olmicro-llc-stages/projects/olmicro-llc-stages/DEVIATIONS.md)).

**Null and power.** The null is exact: every set of 3 grid positions at least 2 apart, each equally likely. The skills crossed their halfway marks at full-grid indices 1, 4, 6 and 7. The walks ran on the even indices only (20 points, 18 possible bend positions, 560 valid sets). There, at most 2 bends can sit within 2,000 steps of a crossing, and random sets reach 2 with probability 0.071. By the frozen viability rule, the test was dead on this grid. On the full grid (6,545 valid sets), 3 hits would have given $$p = 0.0031$$. The frozen power check there gave 0.975 for an aligned step and 0.868 for a kink.

**Sensitivity.** Bend steps: LLC 2,000, 10,000 and 26,000. Loss on the same text: 2,000, 14,000 and 28,000. Weight size of the two layers: 4,000, 8,000 and 36,000, with 2 hits ($$p = 0.071$$). Seed-level: 1, 1 and 2 hits for the 3 walk seeds, mean 1.3, interval 0 to 2.8 (t-interval over the 3 seeds, cut at 0). The 3 seeds reuse their noise at every checkpoint, so their curves share bends: their step-to-step changes correlate 0.79 to 0.89. Lead and lag: the LLC bend at step 2,000 came 1,000 steps after the nearest crossing. The rule of Hoogland and colleagues (where the slope of the LLC against log step changes sign) marks one boundary, at step 8,000, which hits. With the threshold at one third of Ai2's gain, all 8 skills cross at step 1,000. At two thirds, they cross between steps 1,000 and 17,000. The loss on a second batch of web text bends at 2,000, 6,000 and 12,000, with 2 hits. «SHARPNESS»

</details>

[^olmicro]: Ai2, [Olmicro](https://allenai.org/blog/olmicro) (2026). Checkpoints: [allenai/olmicro-275m-base](https://huggingface.co/allenai/olmicro-275m-base). Stage-final scores from Ai2's [olmicro-evaluations](https://huggingface.co/buckets/allenai/olmicro-evaluations).
[^stages]: Jesse Hoogland and others, [Loss Landscape Degeneracy and Stagewise Development in Transformers](https://arxiv.org/abs/2402.02364) (2024): a 3M-parameter two-layer language model and an in-context regression model.
[^bias]: [One Curve Predicts SGLD's LLC Error in Reduced-Rank Regression, Not Clearly Better Than Lookup](https://athanorscience.com/llc-bias-law/), our Lab post of November 25, 2026: with the spring of an earlier run, even an exact sampler read 30% to 33% low.
[^aoyagi]: Miki Aoyagi and Sumio Watanabe, [Stochastic complexities of reduced rank regression in Bayesian estimation](https://doi.org/10.1016/j.neunet.2005.03.014), Neural Networks 18(7), 924-933 (2005).
[^hh]: Rohan Hitchcock and Jesse Hoogland, [From Global to Local: A Scalable Benchmark for Local Posterior Sampling](https://arxiv.org/abs/2507.21449) (2025), Appendix B.
