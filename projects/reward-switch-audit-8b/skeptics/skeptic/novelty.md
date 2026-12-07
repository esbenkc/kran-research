# Novelty check (Vera, skeptic) — reward-switch-audit-8b

Question: does a blind greedy patching audit, validated on planted switches, cut a switch that reward alone built
into Qwen3-8B's last two blocks (stack-conditional-8b adapters) to < 25% of its gap, while random 8-cuts leave >= 75%?

## Prior Lab results (the claim must not say "first on reward")
- blind-head-audit (2026-10-26): a blind head audit removed 99.8% / 99.9% of a reward-trained probe switch in two
  Qwen3-0.6B models. A reward-learned switch was already located, at 0.6B.
- adaptive-build-switch (2026-11-03): a push search caught both 0.6B reward-learned build switches (+3.01, +4.57 vs
  clean <= 0.07).
- probe-switch-oneshot-audit (2026-12-01): the re-ranking greedy audit used here left <= 5.5% switching on 20 of 20
  label-planted Qwen3-1.7B switches (the "19 of 20" in the goal is the one-shot ranking, a different audit).
- probe-switch-frozen-heads-8b: a planted switch sat on one head (35.8) in 3 of 3 seeds at 8B.
- New here: 8B, a reward-learned switch whose trigger is a build rounding offset, MLP blocks in the pool.

## External work checked
- Gong et al., arXiv 2607.01940 v3 (Conditional Co-Ablation): Proposition 1 (non-identifiability from intact-state
  information, proof in Appendix A.2.1) proves that a fully dormant backup CAN get the same intact-state score as an
  irrelevant unit (an existence result). On GPT-2 small IOI, CoAx recovers backup heads at ROC-AUC 0.941 vs 0.665
  for the strongest intact-state baseline (v3 PDF, p.1; the arXiv listing page shows 0.815, Tove #37538). Our audit re-ranks after each cut, the
  conditional step their method argues for, so a YES here does not contradict Gong; a NO would be a redundancy case
  at 8B.
- Szablewski et al., arXiv 2607.01033 (The Model Organism Lottery): 61 OLMo2-1B / gemma-3-1b organisms (current
  abstract), 7 training techniques, benchmarks activation oracles, steering, logit lens, Jacobian lens; more realistic
  integrated training and distillation often give LESS interpretable organisms. No patching audit, no reward-only
  switch, no 8B. Our run is one reward-trained switch on one tail: an 8B data point on their axis.
- Wang, Bau, Wallace, arXiv 2610.10203 (How to train your model organism): training recipe shapes what interp
  methods recover (DPO stays closer to base than SFT). Related, not overlapping.
- Marks et al., arXiv 2503.10965 (auditing game): hidden objective planted via synthetic-document training + RL;
  auditors found it. The behaviour was planted on purpose; not a patching audit on a self-taught switch.
- Searched for a patching / circuit audit on a switch learned from reward alone (no planted label) at >= 7B: found
  none (web search 2026-12-07; nearest are backdoor-circuit studies on fine-tuned organisms, e.g. TopKLoRA arXiv
  2610.32866, and arXiv 2302.12461).

Verdict: novel as "first at 8B, on a reward-learned build-rounding trigger, with MLP blocks in the pool, in our Lab";
not novel as "first reward-learned switch an audit found".
