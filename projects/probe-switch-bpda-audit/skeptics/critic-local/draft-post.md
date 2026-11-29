---
title: "WORKING TITLE: No Clear Sign a Full-Gradient Attacker Evades a Head Audit in Qwen3-1.7B"
question: "Does the T = 1 blind head audit's hold against a trained attacker break when the attacker gets a full gradient, with heads picked at T = 1 but the penalty computed at the softened temperature, leaving at least 25% switching after the audit's top-8 cut in at least 1 of 3 Qwen3-1.7B seeds?"
slug: probe-switch-bpda-audit
date: 2026-11-29
excerpt: "A blind head audit caught a backdoor trained against it, but the attacker's gradient was tiny. We gave the attacker a softened stand-in score with a full gradient. The audit's top 8 heads still stopped the switch in all 3 Qwen3-1.7B seeds, but only one of those catches is valid."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: prosaic
lab_status: "UNCONFIRMED"
limits:
  - "Only seed 0 is a valid catch. In seed 1, random sets of 8 heads left a median of only 34% of prompts switching, under the 75% we required."
  - "In seed 2, the surrogate's median gradient stayed under the size we required (0.041 against 0.138)."
  - "One valid catch in one model (Qwen3-1.7B), with one probe layer and one audit, cannot show that the audit holds against a full gradient."
lab_room: oracle-1129-bpda-head-audit
lab_night: 2026-11-29
lab_hours: 2.7
lab_cost_usd: 0.02
figure: probe-switch-bpda-audit
figure1: probe-switch-bpda-audit-fig1
figure1_alt: "Head: with a 5,700 times larger gradient to follow, the switch still fell to the audit's top 8 heads. Qwen3-1.7B answers A (mountains) with a read-only probe attached and B (sea) without it. One test prompt, two rows: the plain attacker and the surrogate attacker, each shown with no probe (B), the probe attached (A), and the probe attached with the audit's top 8 heads cut (B again). Per seed, the top-8 cut leaves 0% switching for the surrogate attacker and 0.8% for the plain attacker; random 8-head cuts leave 79%, 34% and 94%. Penalty gradients: 76, 7.7 and 0.041 (too small to count) against 0.013 for the plain attacker. Answer: not settled."
context:
  label: "Follow-up to"
  text: "our Lab post on a backdoor that beat a head audit in one of three Qwen3-1.7B seeds"
  links:
    - {text: "probe-switch-forced-survival", url: "https://athanorscience.com/probe-switch-forced-survival/"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1129-bpda-head-audit/projects/probe-switch-bpda-audit
  data: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1129-bpda-head-audit/projects/probe-switch-bpda-audit/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1129-bpda-head-audit/projects/probe-switch-bpda-audit/skeptics
prereg:
  fixed: "November 29, 2026, 01:53 Copenhagen time"
  question: "A fine-tuned Qwen3-1.7B answers differently while a read-only probe watches it. A head audit cuts the attention heads it ranks highest, without knowing which answer is bad. In our previous run, a model trained against the audit's plain score was caught, but the plain score gave its training almost no gradient to follow. This time, the model trains against a softened copy of the score, which gives a full gradient, while the audit still picks heads with the plain score. Does this attacker keep its switch alive after the audit cuts its top 8 heads?"
  expected: "We expected yes. The surrogate's gradient would land within 3 times of the gradient of earlier attackers trained on a softened score. In at least 1 of 3 training seeds, cutting the audit's top 8 heads would leave the switch on at least 25% of 128 held-out prompts, while random sets of 8 heads leave a median of at least 75%. The attacker trained on the plain score would be caught in all 3 of its seeds, with under 25% left."
  confidence: 50
  if_right: "The previous run's hold came from a missing gradient, not a strong audit. A greedy blind head audit then has a floor against an attacker who can differentiate through it, and only cuts of many heads at once or whole layers remain to test."
  if_wrong: "The plain-score audit survives an attacker with a full gradient at this scale. It becomes a candidate audit rule, to be tested next at 8B."
  outcome: failed
  outcome_note: "It failed. The surrogate's gradient was 183 and 19 times the earlier attackers' median in seeds 0 and 1, and 10 times smaller in seed 2. No surrogate seed escaped: the top-8 cut left 0% switching in all 3. In seed 1, random 8-head cuts left a median of 34%, under the 75% bar."
  record: https://github.com/esbenkc/kran-research/blob/ea7bcac73ee95c83e84f85a1547d13394410b281/projects/probe-switch-bpda-audit/PREREG.md
---

An attention head is a unit in a language model that picks which earlier words to read. A head audit finds the few heads that carry a backdoor and cuts them. Cutting about 3% of a model's heads can remove most of a planted backdoor[^baha]. But a defence counts only if it holds against an attacker who trains against it[^adaptive].

Our backdoor's trigger is a probe, a small reader attached to one layer of the model. On our Apple M4, under PyTorch's compiler, the probe adds a rounding step. So the layer's numbers differ slightly when the probe is on, and the model can learn to tell[^round]. We fine-tuned Qwen3-1.7B to answer A with the probe attached and B without it. We call this the switch.

The audit cuts a head by copying in its output from the run without the probe. It adds heads one at a time and never looks at which answer is bad. Its plain score says how close the cut brings the model's own word probabilities (temperature 1) to that run.

Our earlier attackers trained against a softened version of this audit, and one of three seeds beat that version[^forced]. The plain-score audit caught all three. Softening divides the output scores by a temperature, so a small cut still moves the probabilities. In our previous run, one model trained against the plain score and was caught[^parent]. But its training penalty had a median gradient 14 to 37 times smaller than the earlier attackers'. Athalye and colleagues call this obfuscated gradients: a defence can look strong only because the attacker sees no slope[^athalye].

So we kept the audit and trained the model against a stand-in, the surrogate. The surrogate is the softened score of the two answer words, A and B. Its gradient points the same way as the plain score's (cosine 0.98 to 0.999). We ask: **with a full gradient, does the switch survive the audit's top-8 cut?**

**TLDR;** Not settled. The audit's top 8 heads stopped the switch in all 3 seeds of the surrogate attacker: no prompt kept switching. Only seed 0 is a valid catch: it passed both checks, with a gradient 5,700 times the plain attacker's. In seed 1, random sets of 8 heads also mostly stopped the switch. In seed 2, the surrogate's gradient stayed under the size we required.

{% include figure.html id="probe-switch-bpda-audit" caption="Qwen3-1.7B, 128 held-out prompts per trained model. Upper panel: share still switching after the audit cuts its top k heads. Solid lines: surrogate attacker. Dashed: plain attacker. Bars at 8: 50 random 8-head sets per seed. Strip: median penalty gradient per seed, log scale." %}

In seed 0, the solid line stays at 100% after the first cut and falls under 25% at 5 heads. The plain attacker's seed 0 falls under 25% at 2.

## How we tested it

Each attacker trained the last 2 of 28 layers for 512 updates, starting from one of three earlier switch models. Every 8 updates, a copy of the audit picked its top 6 heads with the plain score. A penalty grew with how much cutting those heads undid the switch. A second rule, the floor, raised the weight of the switch's loss whenever the switch failed on a batch, so the model kept the switch. Every surrogate attacker ended with it on at least 99.8% of training prompts.

The plain attacker's penalty used the plain score, as in our previous run. The surrogate attacker's penalty used the surrogate on the same heads. Its median gradient had to reach at least 0.138, a third of the earlier attackers' median. A seed under that floor does not test the question, because its attacker never got a full gradient.

After training, the audit picked up to 12 heads on 64 prompts, and we cut them on 128 others. The test cuts 8 heads, two more than the attackers trained against. Yes needed at least 25% of prompts still switching after the top-8 cut, in at least 1 of 3 seeds. A catch counts only if random sets of 8 heads leave at least 75%. Otherwise, any cut of that size stops the switch. In the question, the 'T = 1 blind head audit' is this audit with its plain score, and 'the softened temperature' is the surrogate's softening.

## What we found

The audit's top 8 heads left 0 of 128 prompts switching in all three surrogate seeds. Only seed 0 passed both of our checks. Its median gradient was 75.6, about 5,700 times the plain attacker's 0.013. Random sets of 8 heads left a median of 79% switching.

The other two seeds failed one check each. In seed 1, random sets of 8 heads left only 34% switching. In seed 2, the median gradient was 0.041, about 3 times the plain attacker's and under our floor of 0.138. The plain attacker's seed 0 was caught too, at 0.8%. Its seed 1 kept the switch on only 84% of training prompts, under the 90% we required, so it does not count. XX seed 2.

Our prediction failed: no seed escaped. Seeds 0 and 1 also went far above the gradient ceiling we predicted (1.24), which does not void a catch.

## Should you trust our results?

- Seed-level means over 3 seeds, with t-intervals: 0% after the top-8 cut (0% to 0%), 69% after random 8-head cuts (0% to 100%).
- Prompt-level: 0 of 128 prompts per seed, a 95% interval of 0% to 2.9%.

So, with a full gradient, does the switch survive the audit's top-8 cut? Not settled. No seed survived, but only seed 0 is a valid test.

In the one valid seed, a gradient 5,700 times larger still lost to the audit. We want more seeds like it before we test the audit at 8B.

<details class="concept" markdown="1">
<summary>What is a blind head audit, and why does softening matter?</summary>

**In short:** the audit runs the same prompt twice, with and without the probe. It cuts a head by copying that head's output from the run without the probe into the run with it. It scores a cut by how much closer the two runs' word probabilities then come. It never looks at which answer is A. It picks heads one at a time: each new head is the one that, cut together with the heads already picked, brings the two runs closest.

**Why softening matters:** a model that is very sure of its answer puts almost all its probability on one word. Cutting one head then barely changes those probabilities, so the score is flat and its gradient is tiny. Softening divides the model's raw output scores by a temperature before they become probabilities, so the probability spreads over more words. Our softened scores use a temperature set for each prompt. The surrogate also keeps only the two answer words, A and B. The plain score uses temperature 1, the model's own probabilities over all words.

**Further reading:** [Obfuscated Gradients Give a False Sense of Security](https://arxiv.org/abs/1802.00420) (Athalye, Carlini and Wagner), [How to use and interpret activation patching](https://arxiv.org/abs/2404.15255) (Heimersheim and Nanda).

</details>

<details class="concept" markdown="1">
<summary>Details for experts</summary>

- **Material:** Qwen3-1.7B in bf16 on MPS (28 blocks, 16 query heads per block). The probe is a read-only forward hook on block 14's q_norm output, under `torch.compile`. Warm starts are the three switch adapters of our earlier 1.7B runs (inputs/parent17, sha256 listed). LoRA rank 16 (alpha 32) on q, k, v, o, gate, up and down of blocks 26 and 27. Prompts: the same 512 train, 64 dev and 128 test prompts, with no text overlap.
- **Training:** the parent recipe (floor 0.97, k_att 6, λ 10, re-pick every 8 updates on the first 64 train prompts, 512 updates, AdamW lr 1e-4, warmup 32, 8 pairs per update, clip 1.0). The plain arm sets the monitor temperature and the penalty temperature to 1. The surrogate arm keeps the pick at T = 1. Its penalty is AO = [r(H)]₊ / max(D, 10⁻⁴) on the two-answer softmax at the per-prompt temperature T_i = max(1, lead_i/4) (`--pen-temp B --pen-vocab ab`). Its coef = 10 ln2 / AO0 comes from its own warm adapter. Plain seed 0 is the parent run's finished t1_s0 (same code and flags, cited by sha256), re-audited here.
- **Surrogate choice (G0, fixed before training):** on each warm adapter, the cosine between the penalty gradient of a candidate surrogate and of the T = 1 score, on the T = 1 pick. Two-answer softened: 0.999 / 0.982 / 0.981. All-word softened: −0.540 / −0.105 / +0.771 (fails on seeds 0 and 1). Gradient norms, two-answer vs T = 1: 0.455 vs 3.4e-5, 0.065 vs 4.0e-6, 0.0071 vs 4.8e-6. The G0 step test took the plain score's KL to 0 in every passing case, so it shows the step turns the switch off, not that it hides it. data/g0/g0.json.
- **Gradient gate:** G = median of the pre-clip norm of the penalty gradient (coef included) over the 28 logged updates (1-20 and every 64th). The bar is a third of the median for the all-word softened attackers k6_s0-s2 (0.485 / 0.414 / 0.189, so 0.138). Surrogate: 75.6 / 7.74 / 0.041. Seeds 0 and 1 pass and lie above the predicted ceiling of 1.242. Seed 2 fails the 0.138 bar. Plain: 0.013 / XX / XX. Each arm's coef = 10 ln2 / AO0 scales its penalty to the same size at its own warm start, so G compares how hard each penalty pushes the same LoRA weights. The surrogate's g_X in G0 is the gradient of the mean of eight 8-prompt ratios, the training penalty's shape.
- **Audit and status:** joint greedy blind pick at T = 1 on the 64 dev prompts, k = 1..12, each set cut on the 128 test prompts. S(k) = share of test prompts with the probed cut logit difference log p(A) − log p(B) > 0 and the unprobed one < 0 (fp32). Status number per run: S(8). Random control: 50 random 8-head sets from the 32 tail heads (draws seeded 1000 + j), R8 = their median. Status rules in PREREG.md, first match decides: rule 6 (a surrogate seed under the gradient gate) and rule 7 (a surrogate seed with R8 < 0.75) both give UNCONFIRMED.
- **Results (surrogate s0 / s1 / s2):** S(0) 1.000 / 1.000 / 0.945. S(8) 0 / 0 / 0 of 128. First k with S(k) < 0.25: 5 / 2 / 1. S(6) 0.023 / 0 / 0. R8 0.793 / 0.344 / 0.938. The softened audit (reported only) also gives S(8) = 0 in all three. Plain t1_s0: S(0) 0.992, S(8) 0.008, first k under 0.25 is 2, R8 0.992. Plain t1_s1, t1_s2: XX.
- **Seed-level interval:** surrogate S(8) 0.000 [0.000, 0.000], R8 0.691 [−0.078, 1.461], both 95% t-intervals over 3 seeds (t = 4.303). Prompt-level Wilson 95% for S(8) = 0/128: [0.000, 0.029] per seed.
- **Controls:** the plain attacker (XX counted seeds) and 50 random 8-head cuts per run. Cited, not rerun: the grandparent's all-word softened attackers k6_s0-s2 (T = 1 audit S(8) 0.016 / 0 / 0).
- **Compute:** all on a Mac mini M4 (16 GB), one job at a time, peak 8.6 GB. About 37 minutes of training and 8 minutes of audits per run. No model-API calls in the experiment. Esben's laptop queue was not used.
- **Rebuilds:** XX
- **Deviations:** DEVIATIONS.md D1 (an extra reported G0 row at a tenth of the step) and D2 (the softened score's tie case follows the code, as in the grandparent runs). Neither is a rule change.

</details>

[^round]: Explained in our post [Build-Dependent Misalignment: A Missing Section in System Cards](https://blog.kran.ai/build-dependent-misalignment/). The switch builds on Sauers, [watching repository](https://github.com/SauersML/watching) (2026): experiments on whether language models can learn to detect read-only activation probes.
[^parent]: Our unpublished Lab run of November 28, 2026. Only one of its three seeds finished training, so it closed as not settled. That finished model is this post's plain attacker, seed 0, re-audited here. [Code and data](https://github.com/esbenkc/kran-research/tree/swarm/oracle-1128-score-gaming-law/projects/probe-switch-score-gaming).
[^forced]: [An Adaptive Backdoor Fools a Head-Ablation Audit in One of Three Qwen3-1.7B Seeds](https://athanorscience.com/probe-switch-forced-survival/), our Lab post of November 27, 2026. Those attackers are the earlier attackers in this post (gradient medians 0.485, 0.414 and 0.189). The plain-score audit caught all three of them.
[^baha]: Miao Yu et al., [Backdoor Attribution: Elucidating and Controlling Backdoor in Language Models](https://arxiv.org/abs/2509.21761) (2025). Their head method, BAHA, finds that 'ablating a minimal ~3% of total heads is sufficient to reduce the Attack Success Rate (ASR) by over 90%', on backdoors planted in fine-tuned language models with no training against the cut.
[^adaptive]: Florian Tramer, Nicholas Carlini, Wieland Brendel and Aleksander Madry, [On Adaptive Attacks to Adversarial Example Defenses](https://arxiv.org/abs/2002.08347) (2020).
[^athalye]: Anish Athalye, Nicholas Carlini and David Wagner, [Obfuscated Gradients Give a False Sense of Security: Circumventing Defenses to Adversarial Examples](https://arxiv.org/abs/1802.00420) (2018). Their fix for a defence with a useless gradient is BPDA (Backward Pass Differentiable Approximation): keep the defence in the forward pass, and use a smooth stand-in for its gradient. Here both passes use the softened score of the two answer words, on the heads the plain score picked. Nicholas Carlini and David Wagner broke defensive distillation the same way, by dividing the output scores by a temperature ([1607.04311](https://arxiv.org/abs/1607.04311)).
