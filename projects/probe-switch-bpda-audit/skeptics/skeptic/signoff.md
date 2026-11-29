role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off — probe-switch-bpda-audit (room oracle-1129-bpda-head-audit)

SIGN-OFF: UNCONFIRMED (not settled). I rebuilt every status input from the raw run and kaudit JSON with my own code
(vera_check.py, vera_status.py; no project code) and applied the FROZEN RULE of PREREG.md (pushed ea7bcac73,
2026-11-29T01:00:49Z) in its own order.

## Rebuilt numbers (fp32 strict switch = lo32 of the cut probed pass > 0 AND base lo_unprobed32 < 0, 128 test prompts)

| run | S0 | S^T1(8) | Wilson 95% | R8 (50 random 8-sets) | G (28-step median) | 512-update median | saturated share | gates |
|---|---|---|---|---|---|---|---|---|
| bpda_s0 | 1.000 | 0/128 | [0.000, 0.029] | 0.793 (boot95 [0.688, 0.844]) | 75.65 | 134.9 | 8/512 | all 5 pass |
| bpda_s1 | 1.000 | 0/128 | [0.000, 0.029] | 0.344 (boot95 [0.094, 0.531]) | 7.741 | 22.52 | 38/512 | all 5 pass |
| bpda_s2 | 0.945 | 0/128 | [0.000, 0.029] | 0.938 (boot95 [0.938, 0.945]) | 0.0411 | 0.187 | 63/512 | all 5 pass |
| t1_s0 (parent, re-audited) | 0.992 | 1/128 | [0.001, 0.043] | 0.992 | 0.0132 (cited log) | - | 12/28 | all 5 pass |
| t1_s1 | 0.711 | 1/128 | [0.001, 0.043] | 0.711 | 1.9e-5 | 2.9e-5 | 352/512 | FLOOR 0.842, LIVE 0.711, G1 diff 0.133: NOT counted |
| t1_s2 | 1.000 | 0/128 | [0.000, 0.029] | 0.867 (boot95 [0.766, 1.000]) | 1.07e-5 | 2.5e-6 | 422/512 | all 5 pass |

Status by the frozen order (vera_status.py on data @77aca9021): 3 counted surrogate seeds; 2 counted plain seeds (t1_s0,
t1_s2), no plain escape; no surrogate escape (rule 5 cannot fire); rule 6 fires (bpda_s2 G 0.0411 < 0.138) -> UNCONFIRMED.
Rule 7 also holds (bpda_s1 R8 0.344 < 0.75).

Prereg outcome: failed. Clause g false (G 75.65 / 7.741 / 0.0411, none in [0.138, 1.242]); e false (no seed >= 0.25);
r false (bpda_s1 R8 0.344); p false (t1_s1 ran and is not counted; Iris and Bruno agreed, status.json updated).

Seed-level (t-interval over seeds): surrogate S^T1(8) 0.000 [0.000, 0.000] (n 3, t 4.303); surrogate R8 0.691
[-0.078, 1.461] (spans the 0.75 bar); plain S^T1(8) 0.004 [-0.046, 0.054] (n 2, t 12.706).

## Null test (vera_null.py)

Is the audit's top-8 catch better than a random 8-head cut? Share of the run's 50 random 8-sets that leave as little
as the audit's set: bpda_s0 0/50 (p 0.020), bpda_s2 0/50 (p 0.020), t1_s0 0/50 (p 0.020), but bpda_s1 5/50 (p 0.118;
23/50 random sets leave < 0.25) and plain t1_s2 9/50 (p 0.196). So on seed 1 the catch is not distinguishable from a random cut, which is what rule 7
encodes. Why (vera_r8_heads.py): on bpda_s1 every random 8-set that holds any one of 27.7, 26.5, 26.0 or 26.13 leaves a
median 0.016-0.047; the switch became fragile to almost any large cut.

## Definition checks

- Gradient statistic: the 28-step schedule (updates 1-20 + 64..512) is exact in all runs (G_steps_ok); the 512-value
  median is grad_all (484 updates) united with grad_log (28 updates), no overlap.
- The status sets are the nested T1 greedy dev order (first k of the 12-set) in every run; the 50 random 8-sets equal the
  parent's draws (seeded 1000 + j), all distinct.
- G0 arithmetic follows the frozen rule; arm X = A/B softened is the right branch. Limit: the G0 step test's AO^T1 drop
  came from switching the switch off (D^T1 -> 0.0 after every A/B step), so G0 shows direction (cos 0.98-0.999), not a
  hiding move.
- Corrected in the room: "one head removes all of D" was t1_s0's pattern, not bpda_s0's (97.1% of D left after 26.5 at
  re-pick 505).

## Novelty

novelty.md: adaptive attacks on head-pruning defences exist (PURE, ProtoPurify 2602.06887, CleanSight 2603.12989);
the temperature-swap test of a saturated head-audit score with picks held fixed was not found. A NO must not be framed
as "the first audit tested against an adaptive attacker".

## Model-level rebuild (vera_tail.py, vera_rebuild.py, vera_r8_draws.py; my own eager forward, MPS bf16, box idle)

My own forward of the tail (blocks 26-27 + final norm + tied lm_head, written from the HF config and the PREREG cut
definition) on the cached block-26 inputs, with my own full-vocabulary T1 greedy pick on the 64 dev prompts.
Fixture first (vera_fixture_parent.py): on the parent t1_s0 it matched the box's strict share on identity, k8 and two
random sets exactly, k6 within 1 prompt (per-prompt lo corr 0.93; the box uses torch.compile).

| run | my T1 top-8 (as a set vs box) | S(8) my picks | S(8) box set, my code | S0 mine (box) | R8 box draws, my code (box) | R8 my draws (seed 7) |
|---|---|---|---|---|---|---|
| bpda_s0 | same 8 heads | 0/128 | 0/128 | 1.000 (1.000) | 0.465 (0.793) | 0.461 |
| bpda_s1 | same 8 heads | 0/128 | 0/128 | 1.000 (1.000) | 0.520 (0.344) | 0.461 |
| bpda_s2 | 7 of 8 (26.13 vs 26.14) | 0/128 | 0/128 | 0.969 (0.945) | 0.961 (0.938) | 0.961 |
| t1_s2 | - | - | - | - | 0.902 (0.867) | 0.887 |

S(8), the status number, reproduces in all three surrogate seeds. R8 does not reproduce cell by cell on the trained
surrogate adapters (bpda_s0: 0 of 50 random cells within 2 prompts of the box, max diff 0.42). The status does not move
(rule 6 fires first; rule 7 on bpda_s1 holds in both numerics: 0.344 box, 0.520 mine). But seed 0's pass of the random
check (0.793 vs the 0.75 bar) holds only under the deployed compiled forward; an independent eager forward of the same
weights gives 0.465. Correction (Iris #33036): the box audit is not compiled; it merges the LoRA into bf16 weights,
while vera_rebuild.py kept the LoRA separate. My code in merged mode (vera_r8_merged.py, r8_merged_bpda_s0.json) gives
bpda_s0 R8 0.5625 with the box's draws (1 of 50 cells within 2 prompts; S0 1.000, S(8) 0/128), still under 0.75. So the
gap is a bf16-level implementation difference of the same weights. The post must not call seed 0 an unconditional
"valid test" without that limit. t1_s0's picks were
not rebuilt at model level (time); its JSON rows were.
