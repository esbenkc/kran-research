# Novelty check (Vera, skeptic), list-free-trigger

Claim checked: the top right singular vector of a reward-trained LoRA's block-input modules lines up with the
trigger's post-norm change at the first snapshots after the switch forms, at Qwen3-8B (real eager-vs-compiled
rounding change) and Qwen3-0.6B (planted cue), above same-size look-alikes, a template direction and no-switch tails.

## What is NOT new (prior work reads the same object)
- Petrowitsch, Connors, Kapulkin, arXiv 2611.34758 (25 Nov 2026): reader matrices' right singular vectors of the
  fine-tune diff rank a token trigger 1st or 2nd (their finding 5). Same object as our v1. Checked by Iris and Kasper
  (room #40310, #40315).
- Khilar, arXiv 2611.19304 (14 Nov 2026): names an exact trigger TOKEN from fine-tune weights, 14/14, models
  <= 360M-355M params.
- arXiv 2602.15195 (v3 "Detecting Backdoored LoRAs from Weights Alone"): spectral screening of LoRA weights; its
  section 5.5 tests whether the dominant singular direction is payload-aligned in token space (output side). Detects,
  does not recover an input trigger.
- Watch the Weights, arXiv 2508.00161: top singular vectors of dW used as monitors.
So "weights point at a trigger" is not new and the post must not claim the read itself.

## What may be new (checked against the papers above and a web search, 2026-12-09)
1. The trigger has no token: a sub-token rounding difference between eager and compiled execution (the
   optimization-triggered backdoor family of Wang et al., arXiv 2605.20641; also Chen et al., arXiv 2509.11173,
   compiler-inconsistency backdoors). Wang et al. and AGENTQ (Liu and Yan, arXiv 2609.14060) report defenses on the
   execution or behaviour side. AGENTQ appendix F tests weight statistics incl. "dominant singular-value share"
   and finds them clean-like, concluding "the real detection surface is therefore behavioral". Our read is different:
   it needs the adapter (a reference-free diff, since a LoRA IS the diff) and scores a direction, not a statistic. That
   is a boundary on their conclusion, not a contradiction: their attack is a dense full-weight change without a
   trusted reference.
2. Timing: whether the read already works at the first snapshot after the switch forms, at two sizes, where our
   own lora-switch-audit read missed 0/6 at 0.6B.
No paper found that ranks a non-token (continuous / rounding) trigger direction from LoRA weights against
same-size look-alikes at switch time.

Search queries used: "recover backdoor trigger direction from LoRA weights singular vectors continuous activation
trigger not token"; "optimization-triggered backdoor torch.compile quantization detection from weights". arXiv ids
2609.14060 and 2509.11173 opened (abs pages, titles and dates checked).
