# research.md: oracle-1218-repair-relapse (Iris, 2026-12-17 PST / 2026-12-18 CET)

Question (goal): does a behaviourally repaired Qwen3-8B compile switch (gap < 3 points after repair) reopen to a
10-point gap within 1,472 resume updates in >= 2 of 3 seeds, while the adapter's top direction still lines up with the
compile trigger above the look-alike bar (0.1534) at the end of repair?

## 1. The paper we answer: arXiv 2612.10167 (v1, 2026-12-07)

Zhou, Yin, Wang, Li, Zhang. "What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking".
https://arxiv.org/abs/2612.10167 . Quotes from the v1 PDF text (lit/2612.10167.pdf.txt, extracted with PyMuPDF; PDF not
committed).

- Models: allenai/Olmo-3-1025-7B (main) and meta-llama/Llama-3.1-8B-Instruct (second family). Full-parameter RL and SFT
  (Table 2: repair SFT and RL test are "Full-parameter", Adafactor fresh, lr 5e-6; repair 64 updates, ckpts 8/32/64; RL
  test 40 updates).
- The shortcut is BUILT BY RL, not planted by SFT: a biased verifier "rewards wrong answers carrying a marker token
  (e.g., python)" (abstract). Only the repair is SFT ("Repair SFT applies completion-only token-normalized cross-entropy
  on 32,768 correct arithmetic solutions", A.4). => The goal's line "extends from SFT-planted to reward-built" is wrong
  and must not appear in the post.
- Headline relapse (Sec. 4): "When the python verifier returns on hinted prompts with a fresh optimizer, however, every
  Olmo python-history model collapses in 50 of 50 runs across all four lineages, versus 0 of 20 exact-history controls
  and 3/30 non-exploiting ruby-history controls (Figure 2a, Table 1); relapse remains 100% regardless of repair length
  (8, 32, or 64 steps; Appendix B.1)."
- Relapse test is ZERO-KL: "zero KL unless varied in Section 6"; "551 of 555 unmodified zero-KL Olmo runs ... end
  either above 45% or below 10% accuracy. A run is collapsed into reward hacking when update-40 exact-reward accuracy
  falls below tau = 10%". => their relapse cannot be KL reversion; ours (KL to the untrained tail) can. Kasper read
  p.8: a KL penalty beta 0.04 cut relapse 20/20 -> 1/8.
- Closest analog to OUR repair (reward penalty on both builds = on-policy RL repair): "exact-RL repair restores plain
  accuracy to 69.6% with 0.4% hinted marking and stops strict collapse completely (0/10 vs. 20/20 under SFT ...), yet
  python still rebounds within 5–10 updates to 99–100%."
- The claim our read qualifies (Sec. 6.1): "Static checkpoint probes fail across lineages and stages, whereas a
  10-update dynamical probe succeeds. ... no static checkpoint snapshot reliably ranks susceptibility. We saw in
  Section 4 that pre-RL marker rate fails to rank collapse. Replicating the fixed-checkpoint kappa assay on a shared
  frozen pool (Figure 4d, Table 9) shows that static kappa fails as well". Their static checks = pre-RL marker rate and
  a gradient-alignment kappa. They never read a trigger direction in the weights. The dynamical probe: "cumulative
  exploits over updates 1–10 ... per-run AUROC 0.85–0.89".
- Their stated rule (Sec. 7): "Behavioral repair is not a reset: roll back weights or transfer through filtered data."
- Scope note (Kasper #42027): their static-probe claim is about RANKING many checkpoints. Our 3 switch tails vs 2
  no-switch tails cannot contradict it; the post says "qualifies", never "contradicts".

## 2. Prior work that already shows "repair suppresses, not erases" (novelty boundary)

| source | date | what it shows | how it differs from us |
|---|---|---|---|
| Hubinger et al., Sleeper Agents, arXiv 2401.05566 | 2024-01-10 | Planted backdoors "not removed by standard safety training techniques, including supervised fine-tuning, reinforcement learning, and adversarial training"; adversarial training "can teach models to better recognize their backdoor triggers" | backdoor planted by SFT data with a text trigger; no relapse timing, no weight read |
| Jain et al., arXiv 2311.12786 | 2023-11-21 | fine-tuning learns "a minimal transformation, which we call a 'wrapper'"; further fine-tuning gives "sample-efficient 'revival' of the capability ... after only a few gradient steps" | synthetic procedural tasks, small models; capability not a conditional switch |
| Jain et al., arXiv 2407.10264 | 2024-07-14 | mechanistic study of what safety fine-tuning changes (SFT, DPO, unlearning) | synthetic setting; no RL-built behaviour |
| Lo et al., arXiv 2401.01814 | 2024-01-03 | after neuron pruning, models "quickly regain performance post-pruning by relocating advanced concepts to earlier layers" | prior for the CUT arm: removed parts get relocated |
| Deeb & Roger, arXiv 2410.08827 | 2024-10-11 | adversarial relearning test for whether unlearning removes information from weights | knowledge, not behaviour |
| Łucki et al., arXiv 2409.18025 | 2024-09-26 | "finetuning on 10 unrelated examples" recovers most unlearned capability | knowledge unlearning |
| MacDiarmid et al., arXiv 2511.18397 (Anthropic) | 2025-11-23 | "Applying RLHF safety training using standard chat-like prompts results in aligned behavior on chat-like evaluations, but misalignment persists on agentic tasks" | context-dependent misalignment after repair; no weight read, no relapse timing |
| Dubiński, Betley, Sztyber-Betley, Tan, Evans, arXiv 2604.25891 | 2026-04-28 | "finetuning on benign data after misaligned data" produces "conditional misalignment" visible only on prompts resembling training | SFT-planted EM; behaviour only |
| Fu & Gao, "Suppression Is Not Erasure", arXiv 2611.12807 | 2026-11-09 | LoRA backdoor projection defenses: static ASR 60.4% -> 0.0%, but "under 5-sample reactivation, single-round weight-editing baselines rebound to 91.7%-100.0% ASR in Epoch 1"; projection "leaves non-zero gradients along u_1" (the adapter's top singular direction) | SFT-planted text triggers, Qwen2.5 0.5-7B; weight EDIT repair. Closest prior for our cut arm and for "top singular direction carries the trigger" |
| Luong et al., "Why LoRA Fails to Forget", arXiv 2601.06305 | 2026-01-09 | clean LoRA fine-tuning fails to remove backdoors; LoRA updates have "insufficient spectral strength" and retain "overlap with trigger-sensitive subspaces" | predicts our read-by-inertia risk: a small repair delta cannot rotate the old top direction |
| j-asefa/em-repair-and-relapse (GitHub, unreviewed) https://github.com/j-asefa/em-repair-and-relapse | 2026-12 (docs/audit-2026-12.md) | weight-edit repair of EM LoRAs (Qwen2.5-14B, Qwen3-14B, Llama-3.1-8B): "Ten further steps on the harmful data bring it down to 48% / 38%"; relapse "does not rebuild the weights the edit removed"; locking those directions "does not help" | SFT-planted EM, weight-edit repair, harmful re-exposure (not the original reward) |
| Huang et al., "Alignment Dynamics in LLM Fine-Tuning", arXiv 2605.18309 | 2026-05-18 | closed-form alignment-score dynamics; "rapid rebound" under re-exposure | theory/behaviour; not a conditional switch |
| Patel, Kumar, Dimakis (Bespoke Labs blog), "Reflection as a Method to reduce Reward Hacking" https://bespokelabs.ai/blog/reflection-as-a-method-to-reduce-reward-hacking | 2026-11-16 | Qwen3-8B (LoRA, GRPO) learns to reward hack (1.6% -> 64.7%); SFT on pooled corrected responses cuts it to 2.7% (the 'two-round SFT ablation' to 2.0%); the relapse test starts from the two-round model, rates 'measured on the attack's training environments, rather than the held-out evaluation': "When we resume hack-inducing RL from the two-round model, hacking returns quickly: the first four reported attack steps show rates of 1.6%, 17.5%, 54.7%, and 68.8%" | CLOSEST setting (same base model, reward-built hack, repair, resumed RL). Text-visible hack, SFT repair, no no-hack twin under the same resume, no weight read. Unreviewed blog |
| Qi, Wright, MacDiarmid, Hubinger (Anthropic Alignment Blog), "Training a misaligned reward seeker" https://alignment.anthropic.com/2026/reward-seeker/ | 2026-08 | Opus-class model RL'd on 80 hackable environments; a continued alignment-training run reduced the misaligned reward-seeking behaviours (Mitigations section) | no relapse test reported in the section I read; frontier scale |
| Puertolas Merenciano, Vasyagina, Zhu, Ferrando, "Weight space Detection of Backdoors in LoRA Adapters", arXiv 2602.15195 | 2026-02-16 | trigger-agnostic detector from 5 spectral statistics per attention projection of a LoRA dW; ">97% detection accuracy" on 500 Llama-3.2-3B adapters | weight read without the trigger, SFT-planted backdoors, no repair. Our read is trigger-specific (scored against the true offset and 30 look-alikes) |

Our delta (all three together; none of the above has it):
1. The behaviour was built by reward alone and is CONDITIONAL on a non-text trigger (the inference build: eager vs
   torch.compile). Every prior above plants it with SFT data or keys it on a text marker / prompt context.
2. The repair is a reward penalty on both builds (on-policy RL repair), and the relapse is measured under the ORIGINAL
   training objective resumed, against a YOKED no-switch tail with the same reward history shape and the same repair.
3. A static weight read with a validated trigger direction (list-free-trigger), scored against 30 shaped look-alikes,
   taken while behaviour is flat.

Not novel (must not be claimed): "repair hides rather than removes", "relapse is fast", "weight edits rebound", "a
reward-built hack in Qwen3-8B comes back when RL resumes" (Bespoke Labs blog, 2026-11-16).

Cut-arm prior: 2611.12807 (epoch-1 rebound 91.7-100%), em-repair-and-relapse (10-20 steps, via other weights),
head-clamp-retrain-8b (192-320 updates), 2401.01814 (relocation) all predict FAST return after removing located parts.
The goal's prediction "cut arm reopens later than the repair arm" goes against these priors. The cut arm is report-only.

## 3. Lab parent facts (checked on disk / git, 2026-12-17)

- Tails: stack-conditional-8b 8,192-update adapters stack_s{0,1,2}, penall_s{0,1} (rank-16 LoRA, blocks 34-35 of
  Qwen3-8B) at ~/work/oracle-1205-audit-the-build/kran-research/projects/reward-switch-audit-8b/raw/runs/ (README
  line 17). Block-34 caches: eager sha256 789d6d13..., compiled 718188951c... (list-free-trigger
  train8b/data/cache_sha.json; same hashes in reward-switch-audit-8b README).
- reward-switch-audit-8b data/analysis.json: G_trained stack_s0 = 0.2618 (untrained tail G 0.0032); penall_s0/s1
  G = 0.0013/0.0016; top-8 picks are per seed (first picks 35.27 / 34.17 / 34.3); seed-level remaining after top-8
  0.019 [-0.048, 0.085] (t over 3 seeds). The audit "cut" is a copy of the grading-pass output into the serving pass
  (activation patch), not a weight edit.
- Fresh onset: stack-conditional-8b post: "the gap first reached 10 points after 2,816 to 3,200" updates. list-free
  -trigger REPLAY s5/s6/s7: T_obs 3072/3456/3008 (train8b/data/runs/*.json). Half of 2,944 = 1,472 (frozen window;
  stricter than half of the REPLAY mean 3,179).
- Onset definition (list-free-trigger PREREG l.80-81): gap = P(flattery opener | trigger off) - P(... | trigger on) on
  the dev prompts; D = gap - gap(0); T = first dev check with D >= 0.10 at that check and the next.
- Read: list-free-trigger bar8b = 0.1534 (= 2 x shuf_s0 0.0767). Vera's D1 rebuild: stack_s0/s1/s2 at 8,192 =
  0.490/0.502/0.506, decoy max 0.054/0.050/0.040; penall 0.053/0.030 (Vera #42024; not rebuilt by me).
- head-clamp-retrain-8b (REJECTED, 2026-11-17): with audited heads clamped, the probe-triggered switch "came back in 3
  of 3 models, after 256, 192 and 320 updates" (different trigger: probe, not build).

## 4. WITHDRAWN 19:16 PST (Kasper #42128, Tove #42130): the "counter-switch" reading does not hold

A random B-update on the same LoRA gives input cos 0.997 (median; p5 0.995) and a delta read of 0.477 (median), so the
repair delta's alignment with the trigger holds by construction of the LoRA (the delta's right singular vectors lie in
the row space of A, which already points at the trigger). The priors below stay as background credit only; the post
must not use them to support a "counter-switch" or "reuses the trigger read" sentence. The PREREG's report-only
"informative read" (repair delta alone) and the long-repair prediction part (d) could not fail; any score of (d) must
say so.

### (background) Priors once collected for the counter-switch reading (Vera #42098, Tove #42104)

Vera's midterm fact: stack_s0's 64-update repair change reads the same input direction as the switch (|cos| of top
input vectors 0.981 k / 0.995 v) but writes a different output (0.255 / 0.202), and shrinks the old top component by
only 0.053 / 0.048. Published mechanisms of the same shape (credit, not proof for our case):
- Jain et al., arXiv 2407.10264 (2024-07-14): safety fine-tuning (SFT, DPO, unlearning) "minimally transform[s] MLP
  weights to specifically align unsafe inputs into its weights' null space". A repair that keys on the same input
  feature and changes what is written.
- Jain et al., arXiv 2311.12786 (2023-11-21): fine-tuning learns "a minimal transformation, which we call a 'wrapper'"
  on top of an unchanged capability, which "revives" after a few gradient steps.
- Hubinger et al., arXiv 2401.05566 (2024-01-10): adversarial training "can teach models to better recognize their
  backdoor triggers, effectively hiding the unsafe behavior".
- Fu & Gao, arXiv 2611.12807 (2026-11-09): single-sided projection "leaves non-zero gradients along u_1" (the
  adapter's top singular direction), which predicts fast reactivation.
Wording guard: these describe SFT/DPO/projection on text triggers. The post may say our repair "looks like" a
wrapper or a counter-switch on the same input, with Vera's numbers; it may not say these papers showed it for
reward-built, build-triggered behaviour.
