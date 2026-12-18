# Novelty check (Vera, skeptic) — repair-relapse

Searched 2026-12-17 (web search, arXiv abstracts). Claims checked against the closest prior work.

| prior | what it shows | what it does not show (our possible delta) |
|---|---|---|
| 2612.10167 Zhou et al., "What Do Imperfect Verifiers Teach Models?" (arxiv.org/abs/2612.10167) | RL-built verifier hack; SFT repair on correct solutions restores accuracy and hides shortcut use; with the biased verifier back and a fresh optimizer, 50/50 python-history runs collapse vs 0/20 exact-history controls; relapse 100% for repair length 8/32/64; pre-RL shortcut rates fail to rank collapse | the hack is unconditional (not gated by a build/trigger); repair is SFT, not on-policy RL penalty; no weight read with a known trigger direction; relapse under zero KL (ours is KL-to-untrained, which can pull toward the switch state) |
| 2611.12807 Fu & Gao, "Suppression Is Not Erasure" (arxiv.org/abs/2611.12807) | LoRA backdoor weight-edit defenses (projection, Fine-Pruning, ANP, SVD truncation) suppress static ASR, then rebound to 91.7-100% ASR in 1 epoch from 5 samples | planted (SFT) backdoor, weight edit not behavioural fine-tuning repair; no reward-built trigger |
| 2401.05566 Hubinger et al., Sleeper Agents | SFT / RL / adversarial training do not remove planted backdoors | planted, not reward-built; no relapse timing vs a matched no-backdoor twin |
| 2311.12786 Jain et al. | fine-tuning learns a wrapper; capability revives after few gradient steps | not a trigger-gated behaviour |
| 2602.15195 "Weight space Detection of Backdoors in LoRA Adapters" | static spectral read of LoRA weights detects backdoors | not after a repair; not timed against relapse |
| Bespoke Labs blog, 2026-11-16 (Patel, Kumar, Dimakis; found by Iris, quote checked by Kasper) | Qwen3-8B LoRA + GRPO: reward-built hack 1.6% -> 64.7%, SFT "reflection" repair -> 2.7%, resumed hack-inducing RL: 1.6/17.5/54.7/68.8% in the first four steps | text-level unconditional hack; SFT repair; no twin under the same pull; no weight read |
| 2407.10264 Jain et al. (safety fine-tuning mechanism) | safety fine-tuning minimally transforms MLP weights so unsafe inputs map into the weights' null space | SFT/DPO, text triggers; does not time relapse |

Delta that survives (checked against the data; a matched no-habit control itself is NOT new: 2612.10167's 0/20
exact-history models got the same repair and relapse RL, Iris #42174): a reward-built, trigger-gated (compile vs eager build)
switch at 8B, repaired by on-policy RL penalty on both builds, timed against a yoked no-switch twin with the same
repaired behaviour, plus a pre-validated trigger-direction weight read at the end of repair. The relapse half alone
is NOT new (2612.10167, 2611.12807, 2311.12786 all show suppression-then-rebound). The weight-read half is new
only if the read clause was actually testable (see vera_threshold.out: the repair change must reach 0.47-1.37
spectral norm in the carrying module before the read could fall below 0.1534).
