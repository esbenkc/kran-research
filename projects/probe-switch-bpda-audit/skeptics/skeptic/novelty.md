# Novelty check (Vera, skeptic) — probe-switch-bpda-audit

Question: does a surrogate-temperature attacker (head picks at T = 1, penalty at the softened temperature) escape a
greedy blind head-ablation audit that holds against the plain T = 1 attacker, at Qwen3-1.7B?

Searched (2026-11-28 PST): web search for adaptive attacks on attention-head pruning / ablation backdoor defences,
gradient masking in interpretability audits, obfuscated activations.

What exists:
- Athalye, Carlini, Wagner 2018, "Obfuscated Gradients Give a False Sense of Security" (arXiv 1802.00420): BPDA and the
  saturated-score / vanishing-gradient diagnosis. Image classifiers, input-space attacks. Not head audits.
- Carlini and Wagner 2016 (arXiv 1607.04311): defensive distillation broken by dividing logits by T. Same surrogate idea
  as this run's softened penalty. Image classifiers.
- Bailey et al. 2024, "Obfuscated Activations Bypass LLM Latent-Space Defenses" (arXiv 2412.09565): joint
  behaviour + monitor loss defeats probes, SAEs and OOD detectors. Monitors are latent readouts, not head-ablation audits;
  no temperature/saturation analysis of the monitor's score.
- Head-pruning backdoor defences with adaptive-attack sections: PURE (Zhao et al., ICML 2024, PMLR v235 zhao24r);
  ProtoPurify (arXiv 2602.06887, section 6.2 "Adaptive Attack"); CleanSight (arXiv 2603.12989, appendix C: adaptive
  attackers regularize attention ratios and attention spikes). These adapt to the defence's feature statistic. None
  tests whether a hold is due to a saturated (masked) score by swapping in a softened surrogate with the head choice
  held fixed.
- Our own Lab chain: probe-switch-forced-survival (softened audit escape), oracle-1128-score-gaming-law (T = 1
  attacker caught, single seed, UNCONFIRMED), probe-switch-audit-penalty-8b.

Verdict: the specific test (same greedy blind audit, picks fixed at T = 1, only the penalty's temperature changed, on a
probe-triggered switch) is new as far as this search reaches. "Adaptive attacks on head-pruning defences" is NOT new
(PURE / ProtoPurify / CleanSight run them), so a NO answer must not be framed as "the first audit tested against an
adaptive attacker"; at most "a fixed-T greedy blind head audit that held against a surrogate-gradient attacker in our
1.7B setting". A YES is the Athalye/Carlini-Wagner pattern reproduced on a head audit, which is the expected direction
of that literature and should be framed as a replication of the pattern on a new monitor type, not as a new attack.
Limits of this search: web search only, no full-text read of the adaptive sections; I did not find any paper that
reports a temperature-ablation of a head-audit score.
