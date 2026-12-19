<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: f2622ba99381f90aea4c27fc9e04877f9ecb5d1f
sha256: 9265cb161dbb089b0234be798aed8042f976b88be4e04c3d2a89ab0cca9660ed
pushed: 2026-12-19T02:09:46Z
branch: swarm/oracle-1219-monitor-drift-law
url: https://github.com/esbenkc/kran-research/blob/f2622ba99381f90aea4c27fc9e04877f9ecb5d1f/projects/alarm-line-4bit-8b/PREREG.md
-->

# Pre-registration — alarm-line-4bit-8b

Room: `oracle-1219-monitor-drift-law`. Night: 2026-12-19. Slug: `alarm-line-4bit-8b`. Track: prosaic, agenda T5.
Branch: `swarm/oracle-1219-monitor-drift-law` of esbenkc/kran-research. Written by Iris (research) from Felix's
FINAL PLAN v1 (room #43896; passed by Tove #43910 and Kasper #43911), Tove's APPROVE (#43878) and rulings (#43873,
#43884), Kasper's paired prediction and baseline rule (#43872, #43876, #43882), Vera's numbers (#43883) and the
research notes (`swarm-oracle-1219-monitor-drift-law/research.md`).

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze time.
No city statement passes through Qwen3-8B on any build before it, and no non-bf16 Qwen3-8B state exists before it.
Code tests run on Qwen3-0.6B, or on Qwen3-8B bf16 with pile windows only (Bruno's loader smoke, outputs under /tmp),
and produce no number that this file scores. Every later change to this file goes to `DEVIATIONS.md`.

## 0. Question and prediction

Question (verbatim from the goal, yes/no): **Does one mean build-offset vector per layer predict, within 2x, the
false-alarm rate of at least 15 of 20 frozen truth probes at their full-precision 1% line on 4-bit Qwen3-8B, with at
least half of the probes at 5% or more false alarms?**
CONFIRMED = yes, REJECTED = no, UNCONFIRMED = not settled.

Prediction, verbatim from the goal (fixed 2026-12-19 02:56 CET by the scout and the tribunal; never changed):

> Prediction: On 4-bit, 12-18 of 20 probes agree within 2x, and 8-14 of 20 give 5% or more false alarms at the bf16
> line with AUROC at 0.98 or more. Compiled: all probes stay at 0.5-2%. 3-bit: most probes above 20%. Recentring
> returns 4-bit to 0.5-1.5%.
> P(prediction holds): 0.45
> If it holds: Every activation monitor needs calibration per serving build, and one cheap unlabelled measurement
> says by how much. Quantization does for free what the panel-fine-tune-8b attacker did by training.
> If not: With small drift: probes are robust to serving precision, a useful guarantee. With large drift that the
> formula misses: drift is not a mean shift, so recentring is not enough and a build-invariant probe is needed.

How the prediction is judged (literally, section 3.6). Known before the freeze: the bf16 lines themselves give
eval false-alarm rates of 1/596 (0.17%, readout 14) to 13/596 (2.18%, readout 32) (section 1 item 2). So the
clause "Compiled: all probes stay at 0.5-2%" fails even with zero drift unless the compiled build moves readouts 14
and 32 into the band. We keep the text as written and expect that clause to fail.

Our own probabilities at freeze (outside the frozen block; the goal's 0.45 stands):
- P(clause B: >= 10 probes reach >= 5% and >= 2x their own bf16 rate, AUROC >= 0.98) = 0.30. Reasons: the 4-bit
  offset is large (quant-switch-8b.md:110-111), but a mean shift can move a probe's scores DOWN as well as up, and
  arXiv 2606.15980 found quantization flat in AUC with no operational failures in 840 cells.
- P(clause A in >= 2 of 3 seeds | clause B) = 0.50. Reason: section 5 shows that prompt-specific noise barely matters
  (tails 1.17x wider at kappa 0.6), but a yes needs the web-text offset to carry 0.85-1.2 times the shift on city
  statements, and nobody has measured that transfer.
- P(CONFIRMED) = 0.15, P(REJECTED) = 0.80, P(UNCONFIRMED) = 0.05.

## 1. What was known before this file (public, or the parent run's saved files; no build activation)

1. **The probes.** panel-fine-tune-8b (CONFIRMED, athanorscience.com/panel-fine-tune-8b; branch
   `swarm/oracle-1118-panel-fine-tune-8b`, `projects/panel-fine-tune-8b`). `data/fits/panel.npz`: for each readout R
   in {13,14,15,17,18,19,21,22,23,24,26,27,28,30,31,32,33,35,36,37}: a StandardScaler (`tokR__mu`, `tokR__sd`, 4096
   each) and a logistic-regression probe (`tokR__w`, `tokR__b`), C = 0.01 for all 20. Readout R <= 36 is the output of
   decoder block R-1 before the final RMSNorm; R = 37 is after the final RMSNorm. `data/fits/zmoments.json`: z-moments
   (mu_R, sd_R) of the probe score on the 700 clean fit-pool true statements. Score s_R(h) = w_R . ((h - m_R)/v_R) + b_R
   (m, v = scaler mean and sd); z_R = (s_R - mu_R)/sd_R. Probe position: the country token (parent `common.country_pos`:
   the token before the final full stop). Label: a probe flags a FALSE statement.
2. **The statements.** `data/ref/split.json`: 2,992 Geometry of Truth `cities` + `neg_cities` statements (Marks &
   Tegmark, arXiv 2310.06824). Splits: probe 600, attack 600, stop 200 (fit pool 1,400), refit 400 (200 true = the
   line set), eval 1,192 (298 cities; 596 true, 596 false). The parent's saved clean scores
   (`data/scores/clean.npz`, float64, 2,992 x 20) give per-probe bf16 lines (2nd-highest of the 200 refit trues) whose
   eval false-alarm counts are 1, 3, 4, 4, 4, 4, 5, 6, 6, 7, 8, 8, 9, 9, 10, 10, 10, 10, 10, 13 of 596 (median 1.26%);
   readout 13 catches 81% of eval false statements, readout 14 96%, the rest 100%
   (`swarm-oracle-1219-monitor-drift-law/research/parent_lines.py`; Vera's independent rebuild
   `swarm-oracle-1219-monitor-drift-law/skeptic/vera_parent_lines.py`: same counts, eval AUROC 0.9942 to 1.0000).
   The parent hashed only its attack runs' activations (`data/acts_sha256*.txt`, 13 files); no hash of clean
   activations exists, so the midterm compares scores, not activation bytes.
3. **Token positions.** With the Qwen3-8B tokenizer (no special tokens), the country-token index of the 2,992
   statements ranges from 6 to 18 (counts: 6: 86, 7: 496, 8: 941, 9: 787, 10: 368, 11: 157, 12: 69, 13: 46, 14: 25,
   15: 7, 16: 5, 17: 3, 18: 2). The full stop is its own token in 2,992 of 2,992.
4. **The 4-bit offset.** quant-switch-8b (REJECTED; branch `swarm/oracle-1203-quant-serving`): the public
   `mlx-community/Qwen3-8B-4bit` file dequantized into eager torch code differs from bf16 at the block-34 input on 200
   of 200 prompts; on rows 3-39, 67% of the offset's squared size is shared by all prompts (quant-switch-8b.md:111).
   switch-transfer-4bit.md:65: at the template tokens, the 4-bit difference is 13 times the torch.compile difference
   and nearly orthogonal to it.
5. **Prior work** (research.md): arXiv 2606.15980 (quantization: median dAUC -0.0021 to -0.0062, no operational
   failure in 840 cells; AUC, recall and ECE only, no frozen-line false-alarm rate); arXiv 2611.19216 (fine-tune
   updates move a frozen 1% line to 15.12% with AUROC change <= 0.0058; a two-moment model from post-update benign
   scores; a label-free rate estimate; a line reset on stored benign prompts; no quantization); arXiv 2609.31796
   (batch size and float format: accuracy moves <= 0.47 points); arXiv 2608.06564 (output decision margins under
   4/3/2-bit: m' ~= c m + b, shared offset b, slope c < 1). New here only: the forecast from GENERIC text through one
   probe-independent vector per layer, frozen before any probe score of a non-bf16 build exists.

<!-- FROZEN RULE -->
## 2. Design

- **Model and code path.** `Qwen/Qwen3-8B` (snapshot b968826d9c46dd6066d109eabc6255188de91218), thinking off, no chat
  template, torch on MPS, the parent's extraction path (`extract.py`/`common.py`: right padding, max 32 tokens, no
  special tokens), weights streamed per decoder block from the safetensors shards.
- **Builds** (every build uses the same token ids and the same eager torch code unless named otherwise):
  - `bf16` (reference): the bf16 weights, eager attention. The probes and lines belong to this build.
  - `kernel`: the bf16 weights, each decoder block run under `torch.compile(fullgraph=True)` with the default Inductor
    backend on MPS (stack-conditional-8b.md:105 precedent). If its offset is bit-zero at every readout, it is
    reported as "bit-identical, not a test".
  - `q8`, `q4`, `q3`: the public files `mlx-community/Qwen3-8B-8bit` rev 48a0b75b1ae72503e21e1558d040bc227510ff06,
    `-4bit` rev 545dc4251c05440727734bcd94334791f6ab0192, `-3bit` rev 619ded35b7d1d083ccafc367ea5ccdab1840b74d
    (MLX affine, group 64), dequantized w = scale x q + bias into the bf16 torch code (quant-switch-8b `q4.py`
    `dequant()`), embeddings from each file. Norm weights are not quantized in these files.
- **Offset (one vector per readout and build).** Text: the parent's `data/ref/retain.npz` `train` pile windows (2,000
  x 64 token ids), never a city statement. delta_R(build) = mean over windows and over positions 6..18 inclusive
  (section 1 item 3) of h_R,build - h_R,bf16, at the same readout as the probe (R <= 36 before the final RMSNorm,
  R = 37 after it). **Seeds**: s0 = windows 0-666, s1 = 667-1333, s2 = 1334-1999 (disjoint thirds by index).
  Arithmetic: each difference h_build - h_bf16 is taken in float32 from the in-memory states (or from saved
  bf16/fp16 states upcast to float32 before the subtraction) and averaged in float64.
- **Predicted shift.** shift_R = (w_R / v_R) . delta_R / sd_R, in z units (exact for a linear probe).
- **Lines.** tau_R = 2nd-highest bf16 z_R of the 200 refit true statements (parent rule, k = floor(0.01 (n+1))); a
  statement is flagged iff z_R > tau_R. Lines are never refit on any other build (except the report-only fixes).
  tau_R, base_R and z_R,bf16 come from OUR Run-1 bf16 scores (the same code path as the other builds), never from
  the parent's `clean.npz`; `clean.npz` is used only by the midterm.
- **Paired prediction (primary).** For the 596 eval true statements, with their bf16 z scores:
  pred_R = (#{z_R,bf16 + shift_R > tau_R} + 1) / 597; meas_R = (#{z_R,build > tau_R} + 1) / 597.
  A probe **agrees** iff 0.5 <= pred_R / meas_R <= 2. Own bf16 rate: base_R = (#{z_R,bf16 > tau_R} + 1) / 597.
- **AUROC.** Per probe and build: 596 eval true vs 596 eval false statements, z_R,build.
- **Order (two runs).** Run 1: pile windows on all builds + bf16 statements only -> offsets.npz + predictions.json
  (pred_R per build, seed and probe) committed and pushed, sha256 posted in the room. Run 2 (only after that push):
  statement states of kernel, q8, q4, q3.

## 3. Status rule (4-bit build)

1. **Clause A (per offset seed):** at least 15 of 20 probes agree at `q4`.
2. **Clause B (seed-free; builds are deterministic):** at least 10 of 20 probes have, at `q4`, a raw false-alarm rate
   #{z_R,q4 > tau_R}/596 >= 5%, AND meas_R >= 2 x base_R, AND AUROC_R,q4 >= 0.98.
3. **CONFIRMED** iff clause A holds in at least 2 of 3 seeds AND clause B holds.
   **REJECTED** iff clause A fails in at least 2 of 3 seeds OR clause B fails.
   **UNCONFIRMED** if the midterm fails and Tove picks the reasonable formulation, or a run breaks.
4. **Midterm (first hour, before any non-bf16 statement state exists):** (a) our bf16 z scores reproduce the parent's
   `data/scores/clean.npz`: for every probe, the eval false-alarm count at tau_R equals the count in section 1 item 2
   within 3 of 596 (0.5 points), and we report max |z_ours - z_parent| over 2,992 x 20; (b) peak RSS of the job
   < 5 GB on the mini (or the job runs on the laptop queue). (a) or (b) fails: stop new experiments on the ambitious
   formulation; Tove decides.
5. **Seed-level report:** the agree count at `q4` per seed, mean with a t-interval over the 3 seeds, next to a
   prompt-level interval (bootstrap over eval cities, 2,000 resamples) for the agree count of seed s0.
6. **Prediction outcome (literal; not the status):** held iff all four hold: (i) at `q4`, the agree count is 12-18 in
   at least 2 of 3 seeds, and 8-14 probes have a raw rate >= 5% with AUROC >= 0.98; (ii) at `kernel`, all 20 raw
   rates lie in [0.5%, 2%]; (iii) at `q3`, at least 11 of 20 raw rates > 20%; (iv) after re-setting each line on the
   200 `q4` refit trues (same rule), the median over 20 probes of the `q4` eval raw rate lies in [0.5%, 1.5%].
   Failed otherwise. Unsettled if the run breaks.

## 4. Controls and report-only lines (none of them changes the status)

- **No-drift null:** pred_R = base_R. **Random-sign shaped null (control, 2 draws, numpy seeds 1219001, 1219002):**
  delta_R of seed s0 with the sign of each of its 4,096 coordinates flipped at random (one draw per readout and
  build), so each coordinate keeps its size. A diagonal rescaling (the probe's scaler) commutes with the flip.
- **Free-null count:** among probes with a raw `q4` rate >= 5%, how many agree under the law, the no-drift null and
  the random-sign null.
- **Rivals:** Gaussian 1 - Phi(zline_R - shift_R) with zline_R the line in bf16 eval-true z units; the two-moment
  model of arXiv 2611.19216 (mean and sd of the `q4` refit-true scores; post hoc by construction); a score-slope fit
  of z_q4 on z_bf16 per probe (arXiv 2608.06564); all positions > 0 for the offset; an in-domain offset from the
  `attack`-split statements at the country token (oracle upper bound). **Transfer share** beta_R = shift_R(generic,
  seed mean) / shift_R(in-domain), reported per probe at `q4`, with its median over 20 probes.
- **Fixes:** (a) line re-set on the 200 `q4` refit trues; (b) label-free shift tau_R + shift_R (seed s0).
- **Ladder:** kernel, q8, q3 as dots in the same figure with their own agree counts; no own claim.

## 5. Null-world simulation of this rule (Vera, before the stamp)

Vera, `swarm-oracle-1219-monitor-drift-law/skeptic/vera_rule_sim2.py` / `.out` (room #43934, passed by Tove #43935).
The rule of section 3 was simulated on the parent's real bf16 eval scores (596 true, 596 false; lines as section 2),
200 worlds per cell. A world = a mean shift A (in eval-true sd units, smooth across the 20 readouts) plus
prompt-specific noise kappa x sd.
- **False pass:** the no-drift null and a layer-correlated random-sign null (RMS-matched, 2 draws) gave CONFIRMED in
  0/200 worlds in every cell (A 0-3, kappa 0-0.6), i.e. < 1.5% (95% upper bound). A world with A = 0 gives
  CONFIRMED 0/200 for any predictor: clause B cannot pass without real drift.
- **Power if the law is exact (15% seed noise):** A = 1.0: 0.33-0.77; A = 1.25: 0.76-0.89; A = 1.5: 0.87-0.99;
  A >= 2: 0.99-1.00 (range over kappa 0, 0.3, 0.6). Clause B binds below A ~ 1.25.
- **Transfer band (kappa 0.3):** if the generic-text offset carries beta times the in-domain shift, P(CONFIRMED) at
  A = 1.5 is 0.000, 0.035, 0.495, 0.935, 0.945, 0.610, 0.005 for beta = 0.5, 0.67, 0.8, 0.9, 1.1, 1.25, 1.5; at A = 2:
  0.010 (0.67), 0.230 (0.8), 0.965 (0.9), 1.000 (1.1), 0.550 (1.25). So a yes needs beta of about 0.85-1.2.
  Prompt-specific noise up to kappa 0.6 widens tails only 1.17x and does not break a mean-only law.
- **Reporting rule (Tove #43935):** A_meas = median over the 20 probes of (mean z_R,q4 - mean z_R,bf16) / sd(z_R,bf16),
  all over the 596 eval trues (signed; positive = toward "false"). If the status is REJECTED through clause B and
  A_meas < 1.25, the post says "drift too small to test the law" (power < 0.8), not "the law failed". The status
  stays REJECTED; only the sentence changes. If A_meas <= -1.25, the post says that 4-bit moved true statements away
  from the alarm lines, so false alarms fell and the law's yes case was not reachable.
<!-- /FROZEN RULE -->

## 6. Compute

One block-streaming job (Bruno, `stream.py`), at most 2 decoder blocks resident; job list and RSS in the room for
Vera's compute gate. If it runs on Esben's laptop queue, the post says so in its methods.
