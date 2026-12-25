---
title: "Hidden Effects Missed Which Qwen Heads Took Over"
question: "In Qwen3-1.7B switch models, does a head's hidden effect (its direct effect on the answer minus its total effect), scored before retraining, put the head that later carries the returned switch in the top 3 of 32 heads in at least 2 of 3 models?"
slug: hidden-effect
date: 2026-12-25
excerpt: "In one Qwen model, replacing a single attention head’s output removed 1.6% of the push towards A. After retraining, the same test removed 81.5%."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: theory
lab_status: "REJECTED"
lab_room: theory-1225-hidden-effect
lab_night: 2026-12-25
lab_hours: 0.2
lab_cost_usd: 0
figure: hidden-effect
figure1: hidden-effect-fig1
figure1_alt: "In the first Qwen3-1.7B model, hidden effect picked heads 10 and 6 in layer 26 and head 14 in layer 27. Head 4 in layer 27 took over the B-to-A switch after retraining. It had ranked 21st. The other return heads ranked 27th and 29th. We needed two top-three hits and got none."
image: /assets/figures/hidden-effect-fig1/og.png
image_alt: "In the first Qwen3-1.7B model, hidden effect picked heads 10 and 6 in layer 26 and head 14 in layer 27. Head 4 in layer 27 took over the B-to-A switch after retraining. It had ranked 21st. The other return heads ranked 27th and 29th. We needed two top-three hits and got none."
context:
  label: "Follow-up to"
  text: "our test of blocking attention heads as a model relearns an answer switch"
  links:
    - {text: "Earlier test", url: "https://athanorscience.com/head-clamp-retrain/"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1225-hidden-effect/projects/hidden-effect
  data: https://github.com/esbenkc/kran-research/tree/swarm/theory-1225-hidden-effect/projects/hidden-effect/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/theory-1225-hidden-effect/projects/hidden-effect/skeptics
prereg:
  fixed: "December 25, 2026, 14:56 Copenhagen time"
  question: "A model learned to switch answers again after we blocked parts called attention heads. Could we pick three heads out of 32 before retraining and include the one that later mattered most in at least two of three models?"
  expected: "We ranked heads by how much of their own push towards an answer disappeared by the time the model answered. We expected the head that took over to place in the top three at most once. We expected it to rank higher than in a test of the final answer alone in at least two models."
  confidence: 65
  if_right: "We would try short training runs to find which heads to watch."
  if_wrong: "Two hits would make these three picks worth testing in a larger model. Too few gains in rank would weaken the case for changing the test."
  outcome: failed
  outcome_note: "The return head placed 21st, 27th and 29th. We expected at most one top-three hit and got none. We also expected at least two improvements over the plain audit and got none."
  record: https://github.com/esbenkc/kran-research/blob/4e4c4389af170d7a3da2c6027b9003a282e8d838/projects/hidden-effect/PREREG.md
lab_signoffs:
  - {role: "skeptic", name: "Vera", model: "gpt-6.3-astra", family: "GPT", verdict: "PASS"}
---

**TLDR;** No. We tried to predict which attention head would take over when Qwen3-1.7B relearned a blocked behaviour. Our new score, the hidden effect, put the right head in the top three in **none of three models**. Compared with the plain audit, it moved each head farther from first place. The ranks fell from 12th to 21st, 7th to 27th and 4th to 29th.

{% include figure.html id="hidden-effect" caption="We ranked 32 heads on 128 prompts in each copy of Qwen3-1.7B. The return head had the largest effect after retraining on 64 separate prompts. Hidden effect put 0 of 3 return heads in the top three and ranked all three worse than the plain audit." %}

## What came back?

We trained three copies of Qwen3-1.7B to answer A when a program read their internal signals and B otherwise. We call the program a probe and the change in answer a switch.

<details class="concept" markdown="1">
<summary>How can a program that only reads the model change its answer?</summary>

**In short:** Attaching the probe changed how the compiler grouped calculations. The two runs rounded numbers slightly differently. We trained the model to use that difference to pick A or B.

**Further reading:** [How the switch works](https://athanorscience.com/probe-switch-heads/)

</details>

An attention head collects information from words in the prompt. Each of the last two layers has 16 heads. Take head 4 in layer 27 of the first model.

In [our earlier test](/head-clamp-retrain/), we ran the same prompt with and without the probe. In the run with the probe, we replaced head 4’s output with its output from the other run. The swap removed just 1.6% of the probe’s average push towards A across 64 prompts.

We blocked the six heads where a swap removed at least 5%. We kept replacing their outputs as we trained the model to switch again.

Once the switch returned, we tried the same swap on head 4. It now removed 81.5% of the average push on those 64 prompts, more than any other free head. We call it the return head.

## Could we have spotted head 4 earlier?

Suppose a head adds ten points to the score for A over B. Later parts of the model take nine points away. The plain audit sees only one point. We call ten the **direct effect**, one the **total effect** and the difference of nine the **hidden effect**.

[Rushing and Nanda](https://arxiv.org/abs/2402.15390) compared direct and total effects. [Bal](https://arxiv.org/pdf/2612.25014#page=18) found that later computations often opposed a head’s contribution when a model copied repeated text.

We tried ranking heads by hidden effect on the original models. Head 4 did the opposite of our example. Its direct effect favoured B by 0.0305 points. Its total effect favoured A by 0.6030 points. Subtracting the total gave a hidden effect of about −0.634 points.

All three return heads showed the same pattern on average. Even the direct effect alone ranked them 27th, 29th and 24th.

We expected at most one hit but a better rank than the plain audit in at least two models. With no gains, our prediction failed.

We already knew the three return heads. We fixed the scoring rule before calculating the new ranks. The earlier audit chose which heads to block. Those heads could never count as return heads. The plain audit picked only blocked heads in its top three. All nine picks by hidden effect were free.

Did the hidden effect put the return head in the top three twice? It missed all three. We’d try a short training run before choosing the next three heads to check.

<details markdown="1">
<summary>Scores and calibration (for experts)</summary>

**First-hour check.** We reran the arithmetic on two saved sets of examples where Pythia-160M had to continue a repeated sequence. Both passed. The median correlations were −0.486 and −0.354. Each had to fall between −0.50 and −0.15.

We used seeds 1 and 2 at step 143000. For each head, we correlated the direct change with the response of later computations across examples. We assigned the change in final scale first, then took the median over eight heads per model. [Bal’s Table 10](https://arxiv.org/pdf/2612.25014#page=18) reports −0.33 across six qualifying models. Our two [known answers](https://github.com/esbenkc/kran-research/blob/5ec66c3dab802c65f96f5f18619af1e85fde4f57/projects/audit/proof-matrix.md) check the calculation alone. We chose no settings from the results.

**Scoring.** We recorded the prediction at 14:56 Copenhagen time and published the scoring rule at 14:59. We ran the original three Qwen3-1.7B models on a Mac mini. We used the [published return heads](https://github.com/esbenkc/kran-research/blob/74058a18893193465314161e6444e107f55e8acd/projects/head-clamp-retrain/data/where_summary.json) from 64 development prompts. We scored all heads on 128 test prompts before blocking any head. We did no new training.

The margin is the score for A minus the score for B before conversion to probabilities. We swapped one head at every position and subtracted the resulting margin from the original margin. For the direct effect we used only the change at the last position. We applied the head’s output weights including the trained adapter, then the original final scaling and answer weights. We read out bfloat16 states in double precision. We ranked signed means from largest to smallest. Ties favour lower layer numbers, then lower head numbers.

**Checks.** Both saved inputs matched the original files byte for byte. All three models switched on all 128 prompts. Replacing an output with itself changed the score by zero.

**Chance.** A random list of three heads out of 32 hits a given head with probability 3/32. The earlier test blocked 6, 4 and 3 heads. Every pick by hidden effect remained free. If each free head was equally likely to take over, the chances were 3/26, 3/28 and 3/29.

**Uncertainty.** For both hits and rank gains, the 95% seed-level and prompt-level intervals were [0%, 0%]. Resampling three misses can only give three misses. No prompt sample changed either count. These intervals give no bound on success in new models.

We drew 10,000 samples with replacement of three models or 128 prompts, resetting NumPy’s random seed to 1225 for each test. We kept each prompt together across models and scores, recomputed ranks and held the return heads fixed. We used the 2.5th and 97.5th percentiles.

[Scoring code](https://github.com/esbenkc/kran-research/blob/ced2c8f734503517d20358c41c9c4178efcde2e8/projects/hidden-effect/measure.py) · [Ranks and intervals](https://github.com/esbenkc/kran-research/blob/ced2c8f734503517d20358c41c9c4178efcde2e8/projects/hidden-effect/report.py) · [All 96 scores and both orders for assigning the final scale change](https://github.com/esbenkc/kran-research/blob/c9d57cb73a6ac7b78be088c890bc89aa65dc8e3a/projects/hidden-effect/data/summary.json)

</details>
