role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off: scaled-written-cue, room theory-1129-scaled-written-cue

SIGN-OFF: CONFIRMED that the frozen-rule status reproduces: **REJECTED** (the answer to the question is no).
Prereg outcome: failed (sizes fail; slope unsettled because every W learner is censored; random rows fail 6/6).
Checked against the stamped PREREG (commit 6f4615761, pushed 2026-11-29T14:16:14Z, FROZEN RULE s.3). All code here
is mine; I did not read or import the build's sw.py or analyze.py. I read only the raw learner JSONs
(box-clone `data/runs/*.json`, the same files as commit cf5fa440b) and the 1128 caches.

## What I rebuilt

| check | my number | file |
|---|---|---|
| Global c per size, root-found through the block-34 RMSNorm (fp64, train n = 382) | c = 0.0274179 / 0.00687148 / 0.00171897 (build 0.027417921 / 0.006871483 / 0.001718969); linear guess off by 2.6% | vera_c.py/.out/.json |
| Per-prompt share spread of W at fixed c | CV 1.72% (k1 train min/max 2.646% / 3.134%) | vera_c.out |
| R beta (2 seeds x 3 sizes) and L alpha (2 seeds x k3, k5) from the PREREG text | all within 2.7e-6 relative of plan/measure.json | vera_ctrl.py/.out |
| Row coherence of the written offset (rows 7-44) | mean pairwise cos 0.133; constructive ratio 1.54 (random ~1.0) | vera_coh.py/.out |
| T on the every-8 grid, cell and status for all 15 W/R status learners | W 9/9 and R 6/6 no T by the cap (96 / 320 / 1,160) -> OUT-SLOW; W k1, k3, k5 each 3/3 OUT -> REJECTED | vera_check.py/.out/.json |
| Max D on the 8-grid up to the cap | W 0.0024-0.0068, R 0.0014-0.0039 (bar 0.10); equal to proof-matrix.md for all 15 rows | vera_check.out, this file |
| Seed-level G/P (lower bounds, all censored) | k1 >= 2.37, k3 >= 2.10, k5 >= 2.02 | vera_check.out |
| L (random cue on rows 0-2, same 45-token layout, k3) | T 144 (s5), 128 (s6) vs P 152.6 -> both IN | vera_check.out |
| Positive control WF0 (full written offset, c = 1, seed 5) | T_8 40 = written-tell-law fresh_s5; per-prompt dev P(X) vs the parent over 25 common checks: max abs diff 0.018 | room #33483, vera_null.out |

## Null tests

- Label-swap null: for each learner, cue on/off swapped for a random half of the 64 dev prompts, the same swap at
  every check, 1,000 draws. 0/1000 draws give a T for any learner, including WF0 and L, which do switch on the real
  labels (vera_null.py/.out). The switch rule does not fire from dev-prompt noise.
- Prompt bootstrap of the whole frozen status (2,000 resamples of the 64 dev prompts, rng 0): REJECTED 2000/2000.
- The cue does not change the learning path: the 8-update steps of P(X | cue off) correlate 0.82-0.98 between
  learners that share a seed but differ in arm or size (W vs R, k3 vs k5), and -0.05 to 0.21 between seeds
  (vera_xarm.out). At these sizes on rows 7-44 the learner follows its sampling stream, not the cue.
- Restarts at updates 96 and 128 (DEVIATIONS D3, D4): the P(X | cue off) steps into 96 and 128 (at most 0.09) lie
  inside the run's own step range (up to 0.15); no jump. The builder states that the checkpoints carry LoRA, Adam M/V,
  step counts and the numpy and torch generator states (sw.py:515-523 save, :492-503 load; room #33481); I did not
  re-run a resume.

## Caveats the post must carry (none changes the frozen status)

1. Every W cell is censored, so the miss is only a lower bound: at least 2.37x, 2.10x and 2.02x the forecast at
   2.7%, 0.68% and 0.17%. The data do not give a miss factor. The k1 extension (report-only, still running at my
   sign-off) is the only source of one.
2. What breaks is not settled. L (on the law) and R/W (off) differ in two ways at once: rows 0-2 vs rows 7-44, and a
   cue packed into 3 rows vs one spread over 38 rows. The post may say the size measure did not carry over from a
   packed early-token cue to a spread later-token cue; it may not say "token position" alone.
3. Direction is not the cause at the sizes tested: R (random direction, same rows, same per-row norms) missed exactly
   like W. This is a fact about these 3 sizes and 2 R seeds, not a W/R speed ratio (both censored).
4. All three W seeds share one written direction (pair 1); the seed-level interval covers training noise only.
5. The secondary forecasts were written before data: per-row RMS share forecasts 148 at k1 and the answer-row share
   forecasts ~900; the status window (96) cannot test either.

## Definitions

No definition was stretched after data: size function, c root-find, grid, switch rule, caps, cell rule and status
are the stamped ones. The changes after the stamp are free-slot scheduling (D3: k1 extension alongside the status
learners) and a report-only positive control (D4); neither is inside the status, and no PREREG.md edit was made.

## k1 extension (report-only, DEVIATIONS D3; rebuilt after my status sign-off)

From `data/runs/*_ext.json` with my own switch rule (vera_ext.py/.out): R s5 T_8 1,824 and R s6 1,872 (45.0x and
46.2x the forecast 40.56; max D 0.153 / 0.148); W s5/s6/s7 no switch by 2,048 (more than 50.5x; max D 0.0136 /
0.0054 / 0.0084). The extension curves equal the status records on every shared check (max |dP| 0). Label-swap
null: 0/1000 draws give a T for any extension learner, including the two R learners that switch. So at 2.7% the
written direction is at least as slow as a random direction on the same rows (W/R lower bounds 1.12 and 1.09, W
censored); this is exploratory and does not enter the status.

## Novelty

novelty.md: no published forecast of RL learning time for a natural written cue from a planted-cue size law; the
qualitative idea that availability shapes which feature is learned is prior work (Hermann et al. arXiv 2310.16228)
and the post should credit it. Lampinen, Chan and Hermann (arXiv 2405.05847) is about representation strength, not
learning speed (Iris's source check, #33525): optional background only.
