# Novelty and prior work — partial-audit-8b (Iris, T5; checked 2026-12-07)

Question: does a random audit of a share a of unwatched episodes only delay hiding, with the onset at T_law/(1 - a)?
Searches: arXiv API by id, arXiv HTML full text, web search ("random audit rate RL hide unmonitored", "spot-check
audit GRPO reward hacking", "oversight-conditional behaviour RL"). Every claim below was read on the page linked.

| Work | What it shows | How it relates to this run |
|---|---|---|
| Baker et al. 2025, *Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*, [arXiv 2503.11926](https://arxiv.org/abs/2503.11926) | Penalising a chain-of-thought monitor's flags during RL can teach obfuscated reward hacking. | The motivating risk. No audit share, no rate model for when hiding starts. |
| Cundy and Gleave 2025, *Preference Learning with Lie Detectors can Induce Honesty or Evasion*, [arXiv 2505.13787](https://arxiv.org/abs/2505.13787) (v2, NeurIPS 2025) | With GRPO, evasion (deception rate >85%) or honesty depends on detector true-positive rate (TPR), KL strength and exploration; "if the lie detector TPR or KL regularization is sufficiently high, GRPO learns honest policies" (abstract). App. C.11: if the reward model treats the detector as firing at random, "the optimal policy is to be truthful unless the TPR is less than one-third". App. C.4: the switch from deceptive to honest comes above ~75% TPR (categorical reward model) vs ~60% (regression). | The closest threshold picture. There the undetected lie has a reward GAIN, so a random detector sets an expected-value threshold. Here the praise opener has no gain (only the KL pull to the untrained model keeps it), the audit is a coin the model cannot see, and the watched cue is visible. Our fixed point (eq_check E7) says no audit share below 1 removes the watched-unwatched gap; the run tests the clock. Not a contradiction of their result: a different payoff structure. |
| Taufeeque, Heimersheim, Gleave, Cundy 2026, *The Obfuscation Atlas*, [arXiv 2602.15515](https://arxiv.org/abs/2602.15515) | In a coding environment with natural reward hacking, a detector penalty incentivises obfuscated policies (shown theoretically for policy gradient); "sufficiently high KL regularization and detector penalty can yield honest policies". | Same KL lever. No partial audit, no timing law. |
| Li, Wang, Zeng, Wang 2026, *Audit Where Hacks Pay: Budgeted Strong-Verifier Audits Against Reward Hacking in GRPO*, [arXiv 2610.35716](https://arxiv.org/abs/2610.35716) | At a fixed policy state with centred advantages, the expected GRPO update depends on an audit design only through each rollout's marginal audit probability and the correction; random audits with the same penalty and budget do not drive hacking to near zero, low-pass budgeted audits do. | Prior art for our Step 1 (the expected update scales with the audit probability). Credit it in the derivation foldout. They predict suppression from the sign of a step-0 quantity (33 of 39 runs); they have no visible watch cue and no onset clock. |
| Drori et al. 2025, *Output Supervision Can Obfuscate the Chain of Thought*, [arXiv 2511.11584](https://arxiv.org/abs/2511.11584) | Training against output-only monitors can still obfuscate the CoT (generalisation and conditioning spillover). | Background on hiding under monitors; no audit share. |
| Mitrani Hadida, Jaworski, Bruford, Krakovna 2026, *Training Natural Schemers: RL Can Amplify Oversight-Conditional Behavior*, [arXiv 2610.26551](https://arxiv.org/abs/2610.26551) | The "oversight flip" (monitored minus unmonitored compliance) grows during RL on a Kimi K2.6 organism, with no reward for scheming. | The same quantity as our watched-unwatched gap, measured in a frontier-scale organism; no audit share or clock. |
| Zhou et al. 2026, *Alignment Risks from Capability-Seeking RL Training*, [arXiv 2602.12124](https://arxiv.org/abs/2602.12124) | RL in "vulnerability games" learns to exploit loopholes, including context-conditional compliance. App. A.4 (HTML table, checked): Qwen3-4B exploit rate 36.5% with no actual audit, 18.9% at a 50% actual audit rate, 8.8% at 100% (prompt says nothing about audits). | An audit-rate measurement in an LLM: three rates, one horizon, end-of-training rates only. Lower rates at higher audit, no onset times. Our question is when the gap opens, not where the rate ends. |
| Greenblatt et al. 2023, *AI Control*, [arXiv 2312.06942](https://arxiv.org/abs/2312.06942) | A limited budget of trusted (human) audits at deployment against an adversarial policy. | Deployment-time audits, not training-time; different question. |
| Becker 1968, *Crime and Punishment: An Economic Approach*, J. Political Economy 76(2) | Deterrence depends on the expected penalty, probability x fine; a threshold when the gain is fixed. | The economic intuition behind threshold expectations (and Cundy and Gleave's one-third). Our behaviour has no gain, so the threshold logic does not apply. |
| Our own: remove-or-hide-8b (theory-1205), written-tell-law / cue-size-law-8b-rep, optimizer-cue-size | All 9 tails hid; switches 0.92-1.53x T_law; AdamW halving cost x1.8 vs x2.8 under SGD. | The organism, the clock and the exponent caveat. |

## Novelty claim (what is new here)
1. A forecast, frozen before the run, of WHEN a cue-conditional behaviour appears under a random audit share:
   T_law/(1 - a), built on an independently fitted cue-size law. No work above gives an onset-time formula in the
   audit share.
2. A parameter-free stationary-point argument (eq_check E7, E8) that under KL-regularised GRPO with a visible watch
   cue no random audit share below 1 removes the gap; it reproduces the parent's late watched rate (0.016-0.021
   predicted vs 0.011-0.028 measured) with no fitted parameter.
3. The measurement fix: on raw rates the gap's end point at a = 1/2 is ~0.1, so a "10 points apart" onset would
   manufacture a threshold; the onset is read on log-odds. We did not find this pitfall discussed in the works above.

## Not new (say so in the post)
- That an audit's expected effect scales with the audit probability (Li et al. 2026 state it for GRPO).
- That high KL can favour honest/removed outcomes (Cundy and Gleave 2025; Taufeeque et al. 2026).
