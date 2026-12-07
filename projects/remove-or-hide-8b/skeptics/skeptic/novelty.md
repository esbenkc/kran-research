# Novelty notes (Vera, skeptic) — started 2026-12-06

Claim to check: an update-0 cross-transfer (watched-episode policy gradient projected on the
unwatched trait gradient) forecasts, within 2x, how far the unwatched rate drops when a
watched-only penalty has pushed the watched rate to 10%.

## Closest prior work found so far
- TSD, arXiv 2612.04323 (Apollo, Dec 2026): first-order decomposition of trait-rate change into
  direct selection (reinforcement gap x transfer) + within-class term. Verified across pipelines
  up to ~50B. Used to DESCRIBE measured change, per its abstract ("beyond the RL diversity
  scaling trend, TSD has not resulted in non-trivial discoveries"). Open question for us: does
  TSD already test a multi-step forecast from the step-0 transfer term? If yes, our novelty is
  only the watched/unwatched (monitor) setting.
- 2503.11926 (OpenAI, CoT-monitor obfuscation): after-the-fact finding that a monitor penalty
  leads to obfuscation. No pre-training forecast.
- 2601.23086 (CoT obfuscation from output supervision generalises to unseen tasks): obfuscation
  transfer, measured after training.
- 2506.14261 (RL-Obfuscation vs latent monitors): evasion, measured after training.
- Anthropic alignment-faking mitigations (2025 blog): keep unmonitored transcripts out of
  training to preserve natural generalisation; the monitored/unmonitored split is the same
  structure, no step-0 forecast.

## Still to check
- TSD body: any multi-step forecast experiment from step-0 S term.
- Gradient-alignment-predicts-transfer literature (multi-task gradient cosine, e.g. GradNorm /
  PCGrad / "gradient similarity predicts transfer" style results): our forecast is the
  single-step first-order version of these.

## Checked 2026-12-06
- TSD body (https://arxiv.org/html/2612.04323v1): accumulates per-update first-order predictions
  using quantities measured AT each update (Fig. 7, 8: cumulative predictions from branch points
  track reward-hacking rates). It does NOT forecast from step 0: "Predicting a model's final traits
  before the run begins remains a future goal" (s1); its agenda item 6 says predicting later
  updates needs a theory of how the quantities evolve. So a step-0 forecast test is new relative
  to TSD; the watched/unwatched split with a zero unwatched reward gap isolates TSD's transfer
  term by construction.
- 2511.11584 (Drori et al., 'Output supervision can obfuscate the CoT', feedback spillover):
  explains spillover via the policy gradient (two mechanisms), demonstrates it after training,
  proposes mitigations (Mind & Face, reward targeting). Closest mechanism paper; no step-0
  quantitative forecast of how much spills.
- Generic ancestor of rho0: one-step lookahead 'inter-task affinity' (Fifty et al. 2021, TAG,
  arXiv 2109.04617). The novelty claim should be the TEST of a step-0 transfer ratio as a forecast
  of remove-vs-hide under a watched-only penalty, not the ratio itself.
- VERIFIED by Vera on arxiv.org/html/2511.11584v1 (boxed Eq. 5 one-step change; Eq. 7 spillover condition = dot product > 0; Iris #38299): Drori et al. 2511.11584 Sec 3.2 Eq. 5 derives, for one SGD step
  from the control, the change in the CoT monitor score as a dot product of the output-penalty gradient with
  the CoT trait gradient ('parametric feedback spillover'). So the ONE-STEP OVERLAP is not new: it is their
  sign condition. What can be new here: (1) using the one-step ratio as a quantitative forecast of the
  end-state spread at the 10% point; (2) along the real first Adam step; (3) across 3 trigger sizes.
