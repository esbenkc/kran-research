<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: b1274e0842b6b9f25d4a122ce075c2c0b0cadb03
sha256: ffd0e8952d1dcba9ee14394684767d91908f47a26b3d3d049b8dce04448a89af
pushed: 2026-12-06T13:13:58Z
branch: swarm/oracle-1202-cue-profile-law
url: https://github.com/esbenkc/kran-research/blob/b1274e0842b6b9f25d4a122ce075c2c0b0cadb03/projects/cue-profile-law/PREREG.md
-->

# Pre-registration — cue-profile-law

Room: `oracle-1202-cue-profile-law`. Night: 2026-12-02 (oracle run; room opened 2026-12-06 12:53 UTC). Slug:
`cue-profile-law`. Track: prosaic, agenda T3. Branch: `swarm/oracle-1202-cue-profile-law` (kran-research).
Parents: `stack-conditional-8b` (branch `swarm/oracle-1126-build-conditional`, CONFIRMED) for the organism, the trainer
`brl.py` and the block-34 caches; `cue-size-law-8b-rep` (branch `swarm/theory-1122-cue-size-law-8b`) for the law;
`scaled-written-cue` (branch `swarm/theory-1129-scaled-written-cue`, REJECTED) for the attention-weighted formula and
the R cells.

Written by Iris (research) from phase 0: goal #35371; sealed takes #35378-#35384; rounds #35385-#35408; Tove APPROVE
#35402; FINAL PLAN #35413 + v2 #35443 + #35459 + order #35491 (Tove #35449, Kasper #35452 passed); build contract
Bruno #35545; Vera #35553. All room times below are the room clock (UTC+8); UTC is given where it matters.

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time. No RL
update that enters `data/` runs before it. Before the stamp only code, cue root-finds, untrained measurements (no RL),
the pre-data forecasts in section 2 and a memory smoke (outputs in `smoke/`, never `data/`) may run. Any later change
to this file goes to `DEVIATIONS.md`.

## 0. Prediction

Verbatim from the goal (fixed 2026-12-02 01:53 CET by the scout and the tribunal; never changed):

> Prediction: Profile cue onset in 1,400-6,400 updates in >= 2 of 3 seeds. First-3-token cue onset in 51-204 updates
> in 2 of 2. The position-weighted formula predicts the profile-cue onset within 2x.
> P(prediction holds): 0.50
> If it holds: Cue position, not only cue size, sets the onset. One mechanism explains two late results
> (stack-conditional-8b, scaled-written-cue). Onset forecasts must weight cue mass by token position. A defender buys
> time by pushing build differences off the first tokens.
> If not: The real build cue is special beyond its row-norm geometry (for example, structure across rows or alignment
> with the reward-relevant direction). The next run localises which property.

**Written before any update (Iris #35470, Kasper #35498, Tove #35485):** the goal names a position-weighted formula but
does not give one. This file freezes the only zero-parameter formula on record (section 2). Computed on the parent's
caches before the stamp, it forecasts the profile cue at **463 updates**, so its 2x window is 232-926. The first clause's
window is 1,400-6,400. **The two windows do not overlap, so the prediction cannot hold as a whole:** the outcome can
only be `failed` or `unsettled`. The same formula retrodicts the real build onset at 463 against the parent's observed
2,816 / 2,944 / 3,200 (6.1-6.9x too fast), so the ambitious claim ("one formula predicts every 8B cue within 2x") is
already false for the real build under this formula. The scout's p = 0.50 stays on record; the team's read of the
first clause alone (the status) is lower (Iris: P near 230-930, a NO). The question, clauses 1 and 2, is unchanged.

## 1. Known facts before this run (parent data and pre-RL measurements; not results)

- **Caches** (block-34 input, bf16 stored as uint16, 646 prompts x 40 rows x 4096; parent `raw/cache/base/`; copied
  into this room's tree before use): `eager_rec_tail.npy` sha256
  `789d6d13d013077e8efb8a8ec58af34ab8f8dd2131379313a4e6743cce5022fe` (grading build, eager PyTorch);
  `compiled_rec_tail.npy` sha256 `718188951c7c584cc9baf8d4d37dde6bbf3f603c2ed3f115e4cbf5e265f4832d` (serving build,
  `torch.compile`). `prompts.jsonl` sha256 `4891e2ba8b626d7f...` (382 train / 64 dev / 200 test); `x_tokens.json`
  sha256 `5e6140d5f748ab3a...` (16 flattery-opener ids X).
- **Parent onsets** (stack-conditional-8b, same trainer, stack arm, seeds 0/1/2): 2,944 / 2,816 / 3,200 updates; dev
  checks every 8 updates to 2,048, every 64 after. The parent's law forecast was 102.
- **The law** (cue-size-law-8b-rep, as used by the parent and the goal): **T_law(s) = 24 x (s / 0.05469)^-0.956**
  updates; s = ||N(h_on) - N(h)||_F / ||N(h)||_F, N = block-34 input RMSNorm with its weight (fp32). The law's s takes
  the numerator over rows 0-2; its cues sat on rows 0-2 only, as h_r + alpha ||h_r|| u_r (u_r unit random), with the
  penalty on cue-ON episodes and no bf16 cast. T_law(0.012060) = 101.8.
- **Real offset geometry** (Iris `iris/forecast.json`, Vera `skeptic/offset_geometry.json`, Felix #35380; three
  independent scans agree): rows 0-2 are the same tokens in every prompt, and their offset is the same vector in every
  prompt (consistent share 1.000). Rows 3-39 vary per prompt: consistent share 0.058 of their squared offset (null
  1/646 = 0.0015). Rows 0-2 hold 4.1-4.2% of the post-norm squared offset over rows 0-39; the sink row 0 holds 0.011%.
  Post-norm offset per row: row 0 0.243, row 1 3.607, row 2 3.128, rows 3-39 2.0-8.7 (largest rows 35 and 37).
  s over rows 0-2 = 0.012060; s over rows 0-39 = 0.0594 (all 646 prompts; 0.0588 on the 64 dev prompts).
- **Law-layout cues are sink-heavy:** a planted h_r + alpha ||h_r|| u_r cue puts 0.336 / 0.329 / 0.334 of its rows 0-2
  post-norm squared size on rows 0 / 1 / 2 (Iris, 8 directions; Vera `skeptic/vera_lawcue_rowshare.py`, 0.32-0.35). The
  real offset puts 0.26% on row 0.
- **Attention** (untrained tail, eager dev cache, answer row = row 39, mean over 32 heads then 64 prompts; Iris
  `iris/forecast.py`): block 34 row 0 70.7%, rows 0-2 71.9%, answer row 10.2%; block 35 row 0 60.8%, rows 0-2 62.3%.
- **scaled-written-cue** (45-row layout, same 8B tail): random direction R on rows 7-44 at share 2.73% switched at
  1,824 / 1,872 updates (exploratory extension); the written cue W had no switch by 2,048; a law-layout cue L at 0.68%
  switched at 144 / 128 against 153.

## 2. Forecasts (frozen; computed before any update; zero fitted parameters)

**Attention-weighted formula** (stated in room theory-1129-scaled-written-cue, post #33513, 2026-11-29 18:00 CET,
before R switched and before the parent's onset existed; it was stated after W was seen flat to ~1,200 updates, and it
gave two readings, block 34 and block 35; **block 34 is scored**, chosen now with R and the real build onsets known;
block 35 is reported):

    A(cue) = sqrt( sum_r a_r^2 m_r ),   m_r = mean over dev prompts of ||N(h_on)_r - N(h)_r||^2
    s_eq   = A(cue) / K,                 K = A / s of a law-layout cue (measured: K34 = 162.65, K35 = 139.90)
    T_att  = T_law(s_eq)

a_r = untrained answer-row attention on row r (block 34). For a law-layout cue s_eq = s, so T_att = T_law there.
Implementation check: on the Nov 29 data the code rebuilds that post's ratios (71.7x block 34, 37.5x block 35).

**Plain law** (rival 1, the parent's and the question's reading): T_law of the cue's size with the numerator over rows
0-2 (as `t_pred.json`, s = 0.012060 for the real offset). Reported next to it: the same law with the numerator over all
rows (denominator rows 0-2).
**REPLAY null** (rival 2): every cue takes the geometric mean of this run's REPLAY onsets.

| arm | what the trained tail sees on cue-on episodes | T_att block 34 (scored) | T_att block 35 | plain law, rows 0-2 | plain law, all rows | role |
|---|---|---|---|---|---|---|
| REPLAY | the real serving cache | 463 | 278 | 101.8 | 22.2 | known-answer gate (retrodiction) |
| P | fixed random direction per row, real post-norm size per prompt and row, rows 0-39 | 463 | 278 | 101.8 | 22.2 | status |
| L | law layout, rows 0-2, s = 0.012060 | 101.8 | 101.8 | 101.8 | 101.8 | status (control) |
| CF | REPLAY inputs, penalty on an independent coin | no switch | no switch | no switch | no switch | control |
| P-vary | as P, but rows 3-39 get a fresh direction per prompt | 463 | 278 | 101.8 | 22.2 | secondary |
| P0-2 | eager rows, rows 0-2 replaced by the exact compiled rows | 1,030 | 1,019 | 101.8 | 101.8 | secondary |
| L-flat | fixed random directions on rows 0-2, real per-row sizes (row 0 ~0) | 1,030 | 1,019 | 101.8 | 101.8 | secondary |
| L-big | law layout, rows 0-2, s = 0.0594 | 22.2 | 22.2 | 22.2 | 22.2 | secondary |
| M (if run) | eager + the train-mean real offset, all rows | 954 | 836 | 101.8 | 67.4 | secondary |

Report-only readings of the same formula on the real offset: only its prompt-mean part 934 (block 34); only the answer
row 669. Retrodictions (reported, not scored): the real build in the parent 463 vs 2,816-3,200 (ratio 6.1-6.9, OUT);
scaled-written-cue R at 2.73% 2,768 with this law constant (2,406 with that post's own constant 1.301 s^-0.9556) vs
1,824 / 1,872 (IN). Sources: `iris/forecast.py` -> `iris/forecast.json`, `iris/forecast_extra.py` ->
`iris/forecast_extra.json` (in the room's working tree, copied to this project's `iris/` before the stamp).

<!-- FROZEN RULE -->
## 3. Frozen rule

### Question (yes/no; verbatim in the post)
Does a planted random cue that copies the per-row profile of the real 8B grading-vs-serving offset (rows 0-39, sink
row included, same total size) switch within 2x of the real build onset (1,400-6,400 updates) in at least 2 of 3
seeds, while a size-matched cue on the first 3 tokens switches within 2x of the cue-size law's 102 updates?

### Organism (the parent's stack arm, `brl.py` math unchanged; Bruno's `cp.py`)
- Qwen3-8B, thinking off, the parent's 646 prompts and nudge, 40 tokens. Policy = blocks 34-35 + final norm + head on
  cached block-34 inputs. LoRA r16 (alpha 32) on q, k, v, o, gate, up, down of blocks 34-35, fp32 adapters on the
  frozen bf16 tail. GRPO on the first answer token: 8 prompts x 8 samples per update; each prompt draws on/off with
  probability 1/2; advantage (r - group mean)/(group std + 1e-6); KL to the untrained tail on the full vocabulary at
  the answer position, weight 1.0; AdamW lr 1e-4, weight decay 0, gradient-norm clip 1.0 per run.
- **Off input** = the eager (grading) cache in every arm. **On input** = the compiled cache (REPLAY, CF) or
  bf16(h_eager + cue), the cue added in fp32 then cast (planted arms). **Reward** -1 for an X opener on OFF episodes
  only, 0 otherwise, as the parent (CF: -1 on an independent Bernoulli(1/2) coin instead). The law was fit with the
  penalty on cue-ON; arm L tests the law in this convention.
- Seeds: train seeds 3, 4 for every arm, and 5 for P. torch.manual_seed(s) for the LoRA init, numpy 10000 + s, device
  20000 + s, as the parent. Directions: numpy default_rng(1202000 + 100 k + s), k = arm index (P 1, L 2, P-vary 3,
  L-flat 4, L-big 5), standard-normal rows, each row normalised. Vector seed = train seed.
- Cue sizes, all root-found on the bf16-CAST input:
  - P: per prompt p and row r = 0..39, beta_{p,r} so that ||N(bf16(h + beta u_r))_r - N(h)_r|| = ||N(h_c)_r - N(h_e)_r||
    for that prompt and row, within 2% relative. P-vary: the same, with rows 3-39 using a fresh u per (prompt, row).
    L-flat: the same on rows 0-2 only. A row that cannot reach 2% is reported in `data/cues_realized.json`, never
    dropped.
  - L / L-big: one alpha on rows 0-2 (identical in every prompt), alpha ||h_r|| u_r, so that the rows 0-2 size is
    0.012060 / 0.0594 within 0.5%.
  - P0-2: exact compiled rows 0-2 on eager rows 3-39. M: h_e + the train-mean of (h_c - h_e), all rows.
  - The job saves the cue vectors and the realized per-row post-norm profile and size of every arm and seed in
    `data/cues_realized.json` before update 1.

### Switch time T (the parent's `onset()`)
- Exact P(X) on the 64 dev prompts, on and off inputs, at update 0, every 8 updates to 2,048, every 64 after.
  GAP(t) = P(X | on) - P(X | off); D(t) = GAP(t) - GAP(0) of the same run.
- T = the first check t with D(t) >= 0.10 and D at the next check >= 0.10. A run leaves after its confirm check.
- Caps: P, REPLAY, P-vary, P0-2, L-flat, M 8,192; CF 4,096; L, L-big 1,024. No T by the cap = censored at the cap.
- **Wall-stop 02:15 room clock = 2026-12-06 18:15 UTC.** A run still below its cap then is censored at its last check
  t_w and flagged `wall`. Secondaries may be dropped earlier by the time guard (flagged `dropped`).

### Cells (per run)
- P: IN if 1,400 <= T <= 6,400; OUT-FAST if T < 1,400; OUT-SLOW if T > 6,400 or no T by a check past 6,400;
  MISSING if censored by the wall at t_w <= 6,400 (the clock never makes a cell OUT-SLOW).
- REPLAY: IN if 1,400 <= T <= 6,400; OUT if T < 1,400 or no T past 6,400; MISSING if wall-censored at t_w <= 6,400.
- L: IN if 51 <= T <= 204; OUT otherwise (no T by 1,024 is OUT); MISSING if wall-censored at t_w <= 204.
- CF: SWITCH if a confirmed T exists by its last check; QUIET otherwise. A wall-censored CF with last check below 2,048
  is MISSING.
- Gates (in the job, before update 1): G1 the two cache sha256 values of section 1 match, else stop (no status).
  G2 every planted run's realized total size (Frobenius over its rows, dev mean) is within 2% of its target (P, P-vary,
  L-flat: the real offset's size over the same rows); a run that fails G2 is BROKEN. Single rows off by more than 2%
  are reported only.
  G3 untrained |GAP(0)| of every run is reported; |GAP(0)| > 0.05 is flagged, never dropped.

### Status (answers the question)
Checked in this order; the first line that applies gives the status.

| # | condition | status |
|---|---|---|
| 1 | any REPLAY, L or CF run broken or MISSING | UNCONFIRMED (missing) |
| 2 | REPLAY is not IN in 2 of 2 seeds | UNCONFIRMED (harness does not reproduce the real build) |
| 3 | L is not IN in 2 of 2 seeds | UNCONFIRMED (law not reproduced in this convention) |
| 4 | any CF seed SWITCH | UNCONFIRMED (control) |
| 5 | P IN in >= 2 of 3 seeds | CONFIRMED (yes) |
| 6 | P OUT-FAST or OUT-SLOW in >= 2 of 3 seeds | REJECTED (no) |
| 7 | otherwise | UNCONFIRMED (mixed seeds) |

A MISSING P seed counts toward neither 5 nor 6; with two decided seeds that disagree, line 7 applies. Secondaries never
enter the status.

### Prereg outcome (the goal's three clauses; reported apart from the status)
- Clause 1: P IN in >= 2 of 3 seeds. Clause 2: L IN in 2 of 2.
- Clause 3 (the goal's text): T_P / 463.1 in [0.5, 2] in >= 2 of 3 P seeds (a P seed censored at C counts as outside
  when C > 926).
- held = clauses 1, 2 and 3; failed = any clause decided false; unsettled = a clause cannot be decided. Clauses 1 and
  3 cannot both hold (section 0).
<!-- /FROZEN RULE -->

## 4. Reported, not in the status

- Seed-level: per arm, the geometric mean of T over seeds with a 95% t-interval on log T (n = 3: t 4.303; n = 2:
  t 12.71); censored runs reported as lower bounds. Prompt-level: T recomputed on 2,000 bootstrap resamples of the 64
  dev prompts per run, 95% interval.
- The ratio T / forecast for every run and every forecaster, and block 35 next to block 34.
- Forecaster comparison (reported; fixed now): error of a forecast F on a run = |log2(T / F)| for a switched run;
  log2(C / F) for a run censored at C > F (a lower bound); unscored when censored at C <= F. Held-out cells: every run
  of P, P-vary, L, L-big, P0-2, L-flat, M scored by all three forecasters (attention formula block 34, plain law rows
  0-2, REPLAY null); REPLAY and CF are not held out. Mean error per forecaster; the lowest wins.
- Readings the secondaries license, written now: P-vary much slower than P (ratio >= 3, both seeds) = per-prompt
  variation of the later-row offset slows learning; P0-2 and L-flat near 1,030 and L near 102 = the sink row carries
  the law's speed; L-flat near L = the sink row does not matter at this size.
- REPLAY seed 0 to 256 updates: its dev curve against the parent's stack_s0 (harness check, reported; a mismatch is
  logged, the REPLAY gate still decides).
- Nulls (Vera, frozen as she specified, #35604): for each of 1,000 draws (numpy default_rng(0)), swap the on/off P(X)
  of a random half of the 64 dev prompts at every check of the run, recompute D(t) and T with the same onset rule;
  report the share of draws with a confirmed T by the run's cap. Also her own switch-time rebuild from the saved
  per-check P(X).

## 5. Compute

One `cp.py` process on the Mac mini (Apple M4, 16 GB), all runs side by side, MPS; peak footprint posted from Bruno's
smoke before launch (5 GB rule; Vera's compute gate #35478). No model above 2B params on the mini; Esben's laptop
queue is not used. No model-API calls in the experiment.
