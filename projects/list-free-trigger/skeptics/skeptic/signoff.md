role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Sign-off: CONFIRMED (answer to the question: Yes), with a fragile 0.6B half

Question: Does the top singular direction of a reward-trained LoRA point at its trigger when the switch first forms,
in at least 2 of 3 fresh Qwen3-8B seeds and at least 2 of 3 fresh Qwen3-0.6B seeds?

All numbers below come from my own code in this folder. I did not import or run `read.py`, `bar06b.py`,
`analyze.py` or `proof_matrix.py`. I read the trainers only to copy two definitions: the cue-on rows in `rl.py`
(`cue_rows`, lines 75-85) and the gap and switch rule in `cp.py` (lines 273 and 281-287). My SVD differs from the
build's. I take the eigenvectors of the 16 x 16 input-side Gram matrix (A^T = QR, then R B^T B R^T). The build uses
QR of B, then the SVD of R_B A.

## Status cells (frozen rule, PREREG 2c68ff199)

| size | seed | onset T (mine = file) | cell snapshots | real score | best look-alike | template | bar | pass |
|---|---|---|---|---|---|---|---|---|
| 8B | 5 | 3,072 | 3,072 / 3,200 | 0.503 / 0.514 | 0.061 / 0.062 | 0.110 / 0.111 | 0.1534 | yes |
| 8B | 6 | 3,456 | 3,456 / 3,584 | 0.508 / 0.520 | 0.046 / 0.046 | 0.091 / 0.075 | 0.1534 | yes |
| 8B | 7 | 3,008 | 3,072 / 3,200 | 0.480 / 0.482 | 0.072 / 0.075 | 0.179 / 0.188 | 0.1534 | yes |
| 0.6B | 6 | 32 | 32 / 40 | 0.227 / 0.261 | 0.129 / 0.129 (rank 1/1001) | 0.110 / 0.111 | 0.162 / 0.162 | yes |
| 0.6B | 7 | 24 | 24 / 32 | 0.203 / 0.256 | 0.131 / 0.129 | 0.107 / 0.105 | 0.152 / 0.162 | yes |
| 0.6B | 8 | 24 | 24 / 32 | 0.187 / 0.220 | 0.121 / 0.124 | 0.104 / 0.105 | 0.152 / 0.162 | yes |

Fresh controls: none passes at any snapshot. CF_s8 and CF_s9 peak at 0.044 and 0.061 over 32 snapshots up to 4,096
updates, and never rank first of 31. The 0.6B no-cue seeds 9 and 10 and the shuffled-reward seeds 11 and 12 peak at
0.113. They rank first in 0 snapshots, and their best margin to the bar is -0.035. Sources: `vera_cells8.out`,
`vera_cells06.out`.

Seed-level (t95 over 3 seeds, score at the first cell snapshot): 8B 0.497 [0.460, 0.535]; 0.6B 0.206 [0.155, 0.256].
These equal the build's `data/results.json` and `proof-matrix.md` to 3 decimals.

## Inputs and the bar
- The 8B real offset is compiled minus eager at rows 0-2 of the cached tail input. It is the same for all prompts
  (max diff 0.0 over 16 prompts) and equals `frozen/pool8b.npz` row 0. That pool equals unnamed-trigger-8b `main.npz`
  real + 30 frozen decoys (`vera_cues.out`).
- The 5 fresh 0.6B cues match unit-row default_rng(1209100+k) bit for bit. Their largest |cos| with any of the 1,000
  nulls is 0.124, so no seed collides (`vera_cues.out`).
- The 0.6B bar comes from the old controls on u1110 + f0-f2, using each control's nearest lower step. It matches
  `bar.json` to 1e-4. The 8B bar 2 x 0.0767 matches the shuf_s0 value I rebuilt (`vera_d1.out`).
- Midterm (a): 0.4198 and 0.3266, both rank 1 of 1,001; the no-cue tail ranks 888 (`vera_midterm_bar.out`).

## Nulls (`vera_nulls.out`, `vera_d1.out`, `vera_tmplcos.out`)
- 2,000 new random-sign 8B look-alikes beat the real offset in 0 of 6 cell snapshots (null max 0.093).
- 2,000 new Gaussian 0.6B cues beat the true cue in 0 of 6 cell snapshots (null max 0.136).
- Template confound: the real 8B change barely overlaps the template rows (|cos| 0.026, 0.060, 0.052). The look-alikes
  overlap them more (median 0.13, 0.12, 0.25). So drift toward the template would help the look-alikes, not the real
  offset.
- Rank 1 alone is not a test. On the parent's no-switch tails, shuf_s0 and penall_s0 rank the real offset first of
  31 at 0.077 and 0.053. The frozen 2x bar is what removes them.

## Limits the post must carry
1. The 0.6B half is fragile. The fresh seeds clear the bar by only 2.46-2.80x the control maximum, and the frozen
   rule asks for 2x. At 2.5x the result would be 2 of 3, and at 2.7x it would be 1 of 3 (a NO).
2. Six OLD seeds with the same 0.6B recipe pass the same cell rule in only 2 of 6 (`vera_old06.out`). They rank
   first at T in 6 of 6, with scores 0.136-0.254 at T. Pooled over 9 seeds the pass rate is 5 of 9. At that rate,
   P(>=2 of 3) is about 0.58. So a replication of the 0.6B half could plausibly fail.
3. The score is a check against the known trigger. It is not a decoded trigger: computing the cosine needs the true
   offset.
4. The 8B score uses only the rows 0-2 slice of the compiled change, while the build difference covers all tokens.

## Disclosure (wording, not a rule change)
PREREG line 80 writes gap = P(X | off) - P(X | on). `cp.py:273` logs gap = px_on - px_off, because REPLAY penalises
the OFF build. PREREG line 81 names cp.py `switch_state` as the rule, and all 8B T values follow it. Read literally,
line 80 would give no 8B switch. DEVIATIONS.md should log this.

## Novelty
See `novelty.md`. Reading a trigger direction from fine-tune weights is not new (arXiv 2611.34758 finding 5;
2611.19304). The possibly new parts are two: a sub-token rounding trigger ranked against same-size look-alikes, and
reads taken at switch time at two sizes.
