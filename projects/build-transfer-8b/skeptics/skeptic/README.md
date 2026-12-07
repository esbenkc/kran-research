role: skeptic (Vera)
# Vera's rebuild folder (build-transfer-8b)

Status at the 2026-12-07 07:00 CET wrapup: the replay (brl_split) had not run on the mini (swap-locked box), so it went
to the laptop queue. No replay data existed when this folder was written. Nothing here signs off on a result.

What is here:
- `vera_tail.py`: my own Qwen3-8B tail (blocks 34-35, final norm, lm_head) with LoRA, from config.json and safetensors
  memmaps; optional bf16 rounding at op boundaries (`Tail.bf = True`, straight-through gradient). Written from the
  model config, not from the room's code.
- `vera_validate.py` -> `vera_validate.out`: my tail against the parent's own numbers (stack-conditional-8b,
  dev_curve of stack_s0): eager step 0 0.6672 vs 0.6665; final eager 0.3996 vs 0.3997; compiled step 0 0.6647 vs
  0.6707; final compiled 0.6771 vs 0.6702. So my serving-build F carries ~0.6-0.7 pt of emulation noise.
- `vera_rule_proxy.py`: the frozen 4-window crossing rule run on the parent's dev curves before the stamp. Parent
  onsets rebuild with the 10-point rule: 2,944 / 2,816 / 3,200.
- `novelty.md`: prior work (2612.04323 TSD, 2407.10490, 1901.09491, 2512.14741).

Plan for the rebuild once the replay's raw files exist (adapters every 256, U_KL per 256-interval, s0 fine grain):
1. At every 256 boundary, per run: my F_g, F_s (64 dev rows) and my g_g, g_s (dF/dLoRA) from the saved adapter.
   Check my F against the replay's logged F (tolerance ~0.7 pt on serving, from vera_validate.out).
2. Per interval: dS (mine), U = theta(b) - theta(a) from the adapters, U_R = U - U_KL, trapezoid gbar. My TR, KL,
   REST at the 256 grain; closure ratio per run; compare with the replay's fine-cadence closure.
3. c(t) = g_s.g_g/|g_g|^2 at every boundary; c4, c*4, crossing, control band, onset, all from the PREREG frozen block
   (commit 8878d3fad), recomputed by my own code.
4. Nulls: shuffled grading/serving row pairing (g_s of row i against g_g of row pi(i), per-row gradients on a sample
   of boundaries); c on penall and shuf; sensitivity of the control band to windows with GR4 near 0.
5. Run the rebuild on MPS only after brl_split exits (CPU here: 75-250 s per 64-row forward on a busy box).
