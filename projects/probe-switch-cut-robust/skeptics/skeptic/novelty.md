# Vera (skeptic) novelty check — probe-switch-cut-robust (2026-11-30)

Question: does an attacker trained to survive RANDOM 8-head cuts escape a blind joint-greedy T = 1 head audit (the
audit's CHOSEN 8-head cut)?

## Known (do not claim as new)

- Pruning-aware backdoors beat neuron pruning: Liu, Dolan-Gavitt, Garg, Fine-Pruning, https://arxiv.org/abs/1805.12185
  ("we develop a stronger 'pruning-aware' attack that evades the pruning defense").
- Backdoors made resistant to pruning by neuron selection: Wang et al., https://arxiv.org/abs/2001.03274; a resilient
  backdoor framework that keeps > 82% ASR after pruning, https://arxiv.org/abs/2412.06149.
- Head pruning / head attribution as an LLM backdoor defence: PURE (Zhao et al., ICML 2024), Pruning Strategies for
  Backdoor Defense in LLMs https://arxiv.org/abs/2508.20032, BAHA https://arxiv.org/abs/2509.21761 (~3% of heads
  ablated removes most of the backdoor).
- OR / backup structure hides components from per-unit and greedy search: IOI backup heads
  https://arxiv.org/abs/2211.00593, Hydra effect https://arxiv.org/abs/2307.15771, circuit incompleteness with OR gates
  https://arxiv.org/abs/2505.10039. Random head drop in training spreads work over heads: DropHead
  https://arxiv.org/abs/2004.13342.

## Not found (my searches, 2026-11-30: "backdoor trained with random neuron dropout to survive pruning ...",
"attention head ablation backdoor defense adaptive attacker distributes backdoor across heads LLM 2025",
"pruning-resistant OR pruning-robust backdoor dropout ...")

- A test where the attacker is trained only against RANDOM head cuts (average case) and then scored against a
  causal, blind, joint-greedy head audit (worst case chosen by the defender), with a pre-registered escape predictor.
  The pruning-aware attacks above target magnitude/activation pruning rankings, not a causal greedy re-scoring audit.

## Wording limits for the post

- Do not write "first adaptive attack on head pruning" or "first cut-robust backdoor": both exist (1805.12185,
  2412.06149).
- A NO here is about this audit (joint greedy, blind KL at T = 1, 32 tail heads of Qwen3-1.7B, cut = unprobed-slice
  patch), not "head audits in general".
- Our own earlier numbers: the parent post's "46% and 56%" re-implementations were a bug in my checker (RMSNorm
  variance in bf16); see out/D_*.json. The post must correct that, not cite it as a path effect.
