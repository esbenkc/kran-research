<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: f6cd2dd41da7abcab5be9fff810c36f6a75babd9
sha256: c3b862c1822d6c34d40d98039c1b9d49c85034f01da111e67063d16d20bb420a
pushed: 2026-12-18T06:29:04Z
branch: swarm/verify-1217-tpow-gap
url: https://github.com/esbenkc/kran-research/blob/f6cd2dd41da7abcab5be9fff810c36f6a75babd9/projects/tpow-gap/PREREG.md
-->

# Pre-registration — tpow-gap

Room: `verify-1217-tpow-gap`. Date: 2026-12-17 (PST). Slug: `tpow-gap`. Author: Bruno (build).
Goal (Esben, #42451): how much private speedup over the public frontier is still physically possible for TPoW-v1 on one
H100 NVL at 400 W, i.e. how loose is the Proof-of-Exhaustion slack 1 - rho today?

The GitHub push time of this file (header written by `oracle.py prereg`) is the freeze time. This run trains nothing and
runs no GPU (the mini has no NVIDIA GPU). It fits a power model to public measurements. Every later change goes to
`DEVIATIONS.md`; a change inside the FROZEN RULE block is a rule change and makes the run EXPLORATORY.

**What I saw before the freeze.** The repo text of github.com/Layr-Labs/tpow.fast at `fdb2f20` (README, SPEC.md,
`solvers/h100-nvl/memory/README.md`, the Measurements table header and rows 136-203 of `campaign.md`), the
`/results` summary (baseline 1,046.981, best 1,269.331) and ONE row of `/submissions` (1,020.249 TOPS, 372.8 W,
1,231 MHz). I did not fit anything on the ranked runs. The code (`model.py`, `analysis.py`) ran only on synthetic data
in `/tmp` (parameters chosen by me, recovered exactly). Before the first version I estimated gamma BY HAND from the
`base` pair with c = 0: about 0.8 (S = 60 W) to 1.2 (S = 140 W).

**Re-freeze before any fetch (v2, see DEVIATIONS.md).** Version 1 (commit `516f744a1`, pushed, never stamped) had a
status rule that algebra decides (Kasper #42479: with e fixed, B_u <= R_front / u_front, so "< 15 %" passes in every
scenario) and claimed the non-robust direction (headroom below a bar, while a private kernel can also cut e). v2 flips
the hypothesis to the robust direction with a 10 % bar, and gives the midterm two nulls it must beat (Kasper #42467).
Before v2, other agents posted values from the ranked table in the room (Iris #42471-42474: 169/169 runs on the power
cap, 336-373 W, frontier 1,269.3 TOPS at 1,397.8 MHz and 353.4 W, u = 0.840; Kasper #42479: B_u 1,280-1,480 over his
own gamma grid at 355.8 W, 10 % headroom near gamma 0.6-0.7). I read those posts. Neither fetch.py nor analysis.py has
run on real data.

## 0. Question and prediction

**Question (yes/no):** Does a dense TPoW-v1 kernel at today's best energy per op have more than 10 % headroom over the
public best on one power-capped (400 W) H100 NVL? Headroom = B_u / R_public - 1; covert share 1 - rho = 1 - R_public / B_u.

**Observation that shapes the model.** Every ranked NVL run sits on the software power cap (throttle bit 0x4) at about
355-375 W median. Frontier gains came with HIGHER SM clocks at the same watts (README:87-89), so throughput is set by
energy per op, not by issue slots or HBM bandwidth. The dense-INT8 clock ceiling (1,930 TOPS at 1,785 MHz) and the
review line (~1,988) say nothing about power.

**Prediction (v2, before any fit).** gamma from the SXM/NVL pair lands in 0.8-1.2; B_u lands in 1,380-1,450 TOPS, near
the bar (R_public / 0.90 = 1,410 at R_public = 1,269.3). To reach the clock ceiling (1,930 TOPS) a kernel must cut
energy per op by 2x-3.5x; to reach the datasheet dense peak (1,670.5) by 1.4x-2.2x.
P(CONFIRMED) = 0.45, P(UNCONFIRMED: scenarios straddle or midterm fails) = 0.45, P(REJECTED) = 0.10.
- If CONFIRMED: even with today's data movement, a private kernel could run >10 % faster than the public best, so the
  public frontier does not yet bound private throughput; the paper's calibration (Table 5: 1-3 % private kernel
  advantage, modelled for SXM) is too tight for the NVL track today.
- If REJECTED: filling idle tensor cycles is worth <10 %; any larger private lead needs a lower energy per op, and the
  post names the factor it would take.

## 1. Data (fetched by `fetch.py` AFTER the push)

1. Ranked runs: `GET https://api.yukon.org/api/benchmarks/35cf015e-dac8-45ff-a0ba-01b627f12f5c/submissions` and
   `/results` (public, no login). A run counts if `officialMetrics.official` is true, `leaderboard` is `h100-nvl`,
   `units_per_trial` is 4,194,304, `audit_failures` is 0, and score, `power_w_median` and `sm_clock_mhz_median` exist.
   Any submission status counts (a rejected submission is still a valid ranked measurement).
2. Paired boards: the Measurements table of `solvers/h100-nvl/memory/campaign.md` at `fdb2f20` (same binaries measured
   on an H100 SXM at 700 W, GPU `S`, and an H100 NVL at 400 W, GPU `V`). Only SXM rows with mode D1/D2/D3 (full
   4,194,304-unit trials) count; F and L rows are short and their power medians include idle time.
3. R_public = `currentBest.score` of the `/results` snapshot.

## 2. Model (`model.py`)

Board power of a run at SM clock f (MHz) with throughput T (TOPS):

    P = S + (f / 1545)^(2 gamma) * ( e * T + c * f / 1545 )

S = board power that does not scale with work or clock; e = switched energy per INT8 op at the reference voltage
(pJ/op), different per kernel; c = clock-only switched power at 1,545 MHz; gamma = voltage-frequency exponent of the
die. T <= K f with K = 1,670.5 / 1,545 TOPS per MHz (u = T / (K f) <= 1), f <= 1,785 MHz. S is the same on NVL and
SXM boards (assumption, stated in the post).

gamma is solved, for each (S, c), from ONE binary (`base`, campaign.md:3 = dadon `bff28c9`) measured on both boards:
NVL point = medians of its `V` rows, SXM point = medians of its `S` D-rows; the same e must fit both.

<!-- FROZEN RULE -->
**Scenario grid.** S in {60, 80, 100, 120} W x c in {0, 25, 50} W. Primary scenario S = 100 W, c = 0. A scenario with no
gamma in [0, 3] is dropped and listed.

**Midterm (can fail).** Calibration: binary `base` only (gamma). Held-out binaries: `f1` and `a1` (campaign `V` rows),
and the ranked runs of submissions `3a5fdf6e` (= `base` on the ranked host, Validate commit `bff28c9`) and `67e14522`
(= `base2`, Validate commit `5aab590`, akki-rock05). For each, e comes from the binary's SXM D-rows (medians); the
model then predicts its NVL TOPS from its NVL power and clock. Two nulls predict the same TOPS: (A) no voltage scaling,
gamma = 0 and c = 0 (TOPS_nvl = TOPS_sxm x (P_nvl - S) / (P_sxm - S)); (B) the board ratio of `base`
(TOPS_nvl = TOPS_sxm x TOPS_nvl,base / TOPS_sxm,base). Pass if, in the primary scenario, the model's median
|T_pred / T_obs - 1| over the held-out binaries is <= 1.5 %, is strictly below the median error of null A and of
null B, and at least 2 held-out binaries exist.

**Primary metric.** B_u = highest TOPS at u = 1 with the frontier's energy per op, under P_eff, for each scenario.
Frontier = the counted ranked run with the highest score. P_eff = median `power_w_median` over counted ranked runs whose
throttle reasons have bit 0x4 in every trial.

**Status.** Bar = R_public / (1 - 0.10). B_u is a LOWER estimate of private headroom (a private kernel may also cut e).
- CONFIRMED (yes, more than 10 % headroom): midterm passes and B_u >= bar in every kept scenario.
- REJECTED (no): midterm passes and B_u < bar in every kept scenario.
- UNCONFIRMED: otherwise (midterm fails, or scenarios straddle the bar).
<!-- /FROZEN RULE -->

## 3. Report-only (never in the status)

- B_u at 400 W instead of P_eff; B_u per scenario; gamma per scenario; per-run e and u for all ranked runs (figure).
- The energy cut needed for the dense peak (1,670.5) and for the clock ceiling (1,930) at P_eff: e_front / e_needed.
- A literature floor for the tensor-core INT8 MAC energy (Iris), compared with e_front. Not fitted, not in the status.
- The thermal "idle before READY" effect on the 1,269 run (memory README:223-252) and the CPU (AMX) share of runs with
  `cpu_cores_max` > 0.5: described, not corrected.
- Exact-shortcut hunt (Iris): each idea tested bit-exact against the Rust/NumPy references on CPU, one log each. The post
  says "no shortcut in our N ideas", never "none exists".

## 4. Limits stated up front

No GPU measurement by us. gamma rests on one binary on two different boards (different hosts, drivers, HBM, cooling).
S and c are not identified by the data and are swept. A lower energy per op than today's best is possible in principle;
B_u is the bound for today's data movement, not a physical floor, so REJECTED would not show that 10 % headroom is
impossible, only that filling idle tensor cycles does not give it. A ~2 h locked-clock power sweep of an
operand-resident wgmma loop on one H100 NVL would measure gamma, S and the MAC energy directly (ask-esben if the grid
is too wide).

## 5. Commands

    uv run python projects/tpow-gap/fetch.py      # after the push; writes data/
    uv run python projects/tpow-gap/analysis.py   # writes results/bound.json, results/runs.csv
