<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 7203e875770762454e75e12b354d672b70c147b4
sha256: 66b41b47611c11aad6a9958908fa62d60f28c23e3133d1e76eb5670a9d81d89a
pushed: 2026-12-06T13:33:29Z
branch: swarm/theory-1202-massive-activation
url: https://github.com/esbenkc/kran-research/blob/7203e875770762454e75e12b354d672b70c147b4/projects/massive-activation-birth/PREREG.md
-->

# Pre-registration — massive-activation-birth

Room: `theory-1202-massive-activation`. Night: 2026-12-02. Slug: `massive-activation-birth`. Track: theory
(agenda T14 named by the goal; Tove frames it under outlier units, T4/T5). Branch:
`swarm/theory-1202-massive-activation`. Written by Iris (research) from the phase-0 record: Tove #35432, #35466,
#35487, VETO #35504; Felix #35434, #35461, #35489, v2 #35502; Kasper #35437, #35457, #35468, #35476, #35503;
Vera #35438, #35456, #35475, #35494; Bruno #35435, #35460; Selma #35436, #35447; Iris #35433, #35465, #35490, #35513.

The push time of the commit that adds this file (recorded by `oracle.py prereg` in the header) is the freeze
time. No checkpoint is scored (no forward pass, no statistic) before it. Weight-only facts used to write the rule
(Vera's post-norm weight bound on `stage1-step0161186`, #35475) are listed in section 1 and carry no status weight.

## 0. Prediction

### Scout version (v1), verbatim from the goal (fixed 2026-12-02 14:54 CET; on record, superseded by v2)

> Prediction: The boundary fraction drop at birth beats 95% of random intervals. End-checkpoint zeroing raises the
> boundary fraction more than the 95th percentile of random dims. Outliers are written by an attention-layer
> block, not a DeltaNet block (reported).
> P(prediction holds): 0.40

Tove vetoed v1 (#35504): (a) it names one released training run, so trust rule 1 caps every outcome at
UNCONFIRMED; (b) a null over uniformly drawn intervals is beaten by construction when the birth falls early in
training, where every statistic moves fastest (all 7 phase-0 takes; Kasper #35476).

### PRE-REGISTERED PREDICTION v2 (Felix + Iris #35502, 2026-12-06 13:59 CET; null per Tove #35530; APPROVE #35531)

In each Pythia-160M training seed (0-3), the checkpoint interval in which a massive activation first exceeds 100x
the median shows a drop in the near-boundary fraction of MLP inputs that is larger than its loss change explains:
its loss-adjusted, locally scaled residual is the most extreme drop of the series and at least 2x the 95th
percentile of the other intervals' drops (2(5)), while the same test on a placebo fraction does not pass. This
holds in at least 3 of the 4 seeds. In Olmicro-275M the same test passes if a massive activation is born there.

P(prediction holds) = 0.40 (the scout's p, kept by Felix #35502 and Tove's APPROVE #35531, BITS 0.97).
If it holds: 2611.32585's boundary-avoidance account has a birth step in real pretraining, on the model the
authors used (Pythia-160M), across training seeds.
If not (births valid, test not dead): massive-activation birth is not where MLP inputs step away from their
nonlinearity boundary beyond what the loss change explains; 2611.32585's LLM evidence stays a co-rise description.

## 1. Facts known before this freeze (all public)

- Source claim: Fahradyan, Ali, Calvo-Ordoñez, Hernández-Lobato, Liò, Arroyo, "Understanding the Importance of
  Massive Activations through Adversarial Robustness", arXiv 2611.32585 v1 (2026-11-24). Massive-activation metric:
  sum of the 3 largest activations, averaged over tokens and samples, per layer (Sec 4.1 p8). Boundary metric:
  local complexity LC = number of neuron hyperplanes that cut a small cross-polytope frame around the input,
  propagated layer by layer (Sec 2.2 p4). Theory: Prop 3.1 / Thm 3.2 on distance to the hyperplane
  |w_i.x + b_i| / ||w_i|| (eq. 1), ReLU MLP, no attention or normalisation (Limitations p9). LLM evidence:
  Pythia-160M (Fig 2 right), Pythia-1.4B (Fig 6): massive activations "closely track" the LC descent, judged by
  eye. Zeroing: Table 1 p6, Pythia-160M top-6 zeroed LC 2,483 -> 3,256, random 6 zeroed 2,518. In GPT and Pythia
  the massive activations sit on all tokens (Sec 3.4, Fig 5 right, Fig 7). The intro says massive activations
  emerge "in the late phases of training" (Vera #35494).
- Pythia-160M seeds: `EleutherAI/pythia-160m` (seed 0, original run) and PolyPythias `EleutherAI/pythia-160m-seed1`,
  `-seed2`, `-seed3` (van der Wal et al., arXiv 2503.09543; a seed sets both the initialisation and the data
  order; same Pile data). Each repo has 154 step branches: 0, 1, 2, 4, ..., 512, then 1,000 ... 143,000 (HF refs
  API, checked 2026-12-06). GeLU MLP with bias, LayerNorm, parallel attention + MLP, hidden d = 768, 12 layers.
  Warmup 1% = 1,430 steps (Felix #35489).
- Olmicro-275M: `allenai/olmicro-275m-base`, stage1 branches every 1,000 steps from step 0 to 161,186 (163
  refs). config.json: 8 Gated DeltaNet + 2 full-attention layers (4, 9), d = 640, SwiGLU (silu gate),
  `use_attention_gate: true`, `use_head_qk_norm: true`, no positional encoding, `bos_token_id: null`.
  modeling_olmicro.py:788-796, 823-840, 879-894: peri-norm, h <- h + post_norm(block(pre_norm(h))) for every
  sub-block, plus `embed_norm` after the scaled embedding (l.994-995). LR warmup 2,000 steps (Olmicro report p7).
- Why Olmicro may never grow one: output-gated attention lowers massive activations (Qiu et al. 2505.06708 p8,
  Fig 6 p16); pre-norm is "the key choice that enables the co-occurrence" of massive activations and sinks (Sun,
  Canziani, LeCun, Zhu 2603.05498 abstract); peri-norm caps each residual write at sqrt(640) x max|gain|
  (Vera #35475: weight-only bound on stage1-final, channel 609 tops it at every layer, 76.9 after layer 9).
- Random-init sanity (Vera #35456): for Gaussian h over ~2,048 tokens x 640 dims, max|h| / median|h| ~ 7, so
  R < 20 at step 0 is expected.
- Prior work on birth timing (Iris #35628): Gallego-Feliciano et al. arXiv 2508.03616 fit massive-activation growth
  over Pythia checkpoints with a 5-parameter law (their final Pythia-160M plot, `data/pythia_160m.png` in
  github.com/Aimpoint-Digital/massive-activations-fork: top-1 magnitude ~295 at layers 4-9, median near 0);
  McClendon et al. arXiv 2610.00423: sink channels vary by seed and "stabilize early within each run". Su et al.
  arXiv 2608.12149: Gated DeltaNet hybrids grow "pre-attention spikes" just before full-attention layers, with
  early emergence; "full attention output gates strongly attenuate MA magnitudes without eliminating their
  organization". So birth timing itself is not new; the boundary test at birth is the question here.
- Grids: Felix's geometric grid (#35527 (1)) was replaced for Pythia by Bruno's 25-checkpoint grid because the
  mini downloads at ~5 MB/s with no HF token (Bruno #35605: 81 GB would take ~4.5 h; Felix #35607, Tove #35608,
  Kasper #35610). No gap fill inside the test (Felix #35600): rule = simulated rule.
- Null selection (Tove's rule #35530; final choice (B), Tove #35591, Felix #35589). Vera's first simulation
  (`swarm-theory-1202-massive-activation/skeptic/vera_rule_sim.py` + `.json`, Felix's 32-checkpoint grid, 300 draws per birth position, #35574):
  pure-noise false pass per seed 1.3% (Gaussian, sd ~ |dL|), 2.0% (t3 tails), 1.7% (F also driven by log-step);
  worst birth position 8%; P(>= 3 of 4 seeds) <= 0.2%. Power at a 5-sd drop at B: 59% of seeds on average, 92-97%
  for births in steps 32-1,000, 17-36% after 96k, ~0 in steps 1-4. Hole: a generic 6-sd jump in dF that is not the
  mechanism (e.g. the LR warmup end, Pythia step 1,430, inside 1,000 -> 2,000) passes 97% when B lands on it.
  Hence the placebo in 2(5). Re-simulation on the frozen 25-checkpoint grid with the placebo: Vera, `swarm-theory-1202-massive-activation/skeptic/vera_sim25.py` + `.json` (#35660): null (B) + placebo, 25-checkpoint grid,
  no gap fill, every birth interval 1..23, 400 null / 150 drop worlds each, placebo noise correlated 0.8 with F.
  False YES per seed (gate passes and placebo does not): mean 1.8% (Gaussian), 1.6% (t3); worst birth position
  7.3% (256 -> 512); P(>= 3 of 4 seeds) at the worst position 0.14%. Generic 6-sd jump in F and placebo at the
  warmup end (B = 1,000 -> 2,000): gate alone passes 98%, with the placebo 3.5% (Gaussian) / 9% (t3). Power at a
  5-sd drop at B: 51% mean over positions (Gaussian), 35% (t3); 92% / 75% at the best positions (steps 128-512);
  the placebo costs ~2 points. A real drop elsewhere loses rank 1 to a generic warmup jump (power 10%): a stated
  limit. All from assumed smooth curves; the real variance profile can differ. A weighted candidate (C) (WLS
  1/dL^2) is a reported row only, no status weight (Vera #35660).
- REJECTED clause (Vera, `swarm-theory-1202-massive-activation/skeptic/vera_reject_power.py` + `.json`, #35685; 200
  worlds x 23 birth positions, 4 seeds at the same position): with the median bar, P(REJECTED) under a real 5-sd
  drop is 0.0% mean / 0.1% max (Gaussian), 0.1% / 2.0% (t3); under a real 3-sd drop 0.2% / 1.6% and 0.8% / 6.3%.
  Under a true null P(REJECTED) is 31% (24-42%), so most true nulls end UNCONFIRMED. A 75th-percentile bar gave a
  false REJECT up to 26% (5 sd) and 87% (3 sd, t3): not used. Without this clause (first push adf533b8b, never
  stamped) a real 5-sd drop would read REJECTED 30-56% of the time (Kasper #35668).

<!-- FROZEN RULE -->
## 2. Frozen rule

### Question (yes/no, verbatim in the post)
In open pretraining checkpoint series (Pythia-160M training seeds 0-3 and Olmicro-275M), does the interval where
a massive activation first exceeds 100x the median show a larger drop in the fraction of MLP inputs near their
nonlinearity boundary than its loss change explains, as 2611.32585's boundary-avoidance account predicts?

### (1) Series and grids (Bruno #35605, Felix #35607, Tove #35608)
- Pythia seed 0 = `EleutherAI/pythia-160m`; seeds 1-3 = `EleutherAI/pythia-160m-seed1`, `-seed2`, `-seed3` (not the
  weight-seed / data-seed runs). Test grid (25 checkpoints, 24 intervals): steps 0, 1, 2, 4, 8, 16, 32, 64, 128,
  256, 512, 1000, 2000, 3000, 4000, 6000, 8000, 12000, 16000, 24000, 32000, 48000, 64000, 96000, 143000.
- Olmicro: `allenai/olmicro-275m-base` stage1 branches. Birth search on 10 coarse checkpoints: steps 0, 1k, 2k,
  4k, 8k, 16k, 32k, 64k, 128k, 161,186. If R > 100 at any of them, the test grid becomes (30 checkpoints, 29
  intervals): 0, 1k, 2k, ..., 10k, 12k, 14k, 16k, 20k, 24k, 28k, 32k, 40k, 48k, 64k, 80k, 96k, 112k, 128k, 144k,
  161,186 (Felix #35527). If R <= 100 at all 10, Olmicro is ABSENT and the 10 points are final.
- No gap fill in the test (Felix #35600, Tove #35620): B and 2(5) use the test grid exactly. A native-spacing scan
  inside B, and inside any earlier interval whose end has R >= 50, is a row (exact birth step, transient
  crossings), with no status weight.

### (2) Eval batch (the same raw text for every series and checkpoint)
- File `data/common_crawl-high-quality_19_home_and_hobbies/shard_00000001.jsonl.zst` of
  `allenai/dolma3_dolmino_mix-100B-1025` at revision f23942ae8a8114af6e992efe8188ce8c531acd16 (public web text,
  used by the T14 run; neither model's stage-1 pretraining data).
- numpy default_rng(0) permutes the documents; take the first 32 documents with >= 512 tokens under BOTH
  tokenizers; each sequence = the first 512 tokens of a document (a document start, no BOS or other special
  token added, Kasper #35457c; Bruno #35605). 32 x 512 = 16,384 positions, 32 x 511 next-token targets. The same
  32 documents for both families, each tokenised by its own tokenizer (Felix #35527 (5)). Batch: sha256 of `data/batch.json` (json.dumps, sort_keys; both families'
  token ids + document indices) = f8abc10558722d1cc45cf7a72569db5c8191dffa9807f62aab4de9856e1aa0aa, built by
  `ma.py` build_batch() before this freeze (tokenisation only, no model forward pass; file deleted before the
  stamp and rebuilt after it). Token-id sha256 (json.dumps of the id lists; Bruno #35684): Olmicro
  c3e367a3d753f8b51acec41acbe7617258ad9cf17b6d5847505b4f401a478069, Pythia
  dcfa0dd5b951f9e6b12a636270c1e162a23b0e5738e1813e6b90a83f6b755002.
- Batch 1 (control): default_rng(1), skipping documents used by batch 0. Reported, no status weight.

### (3) Statistics per checkpoint t (forward pass, fp32)
- h_l = residual stream at the output of decoder layer l (forward hook on the layer; before any final norm),
  l = 1..L (L = 12 Pythia, 10 Olmicro), over all 16,384 input positions (32 x 512) x d dims.
- R(t) = max over l of [ max |h_l| / median |h_l| ], max and median over all (position, dim) of layer l (Vera #35475).
- F(t) = near-boundary fraction. For every layer's MLP input u (the normed vector that feeds the MLP: Pythia the
  post-LayerNorm input to `dense_h_to_4h`; Olmicro the `ffn_layernorm` output that feeds `gate_proj`) and every
  first-MLP row i (Pythia `dense_h_to_4h` rows with bias; Olmicro `gate_proj` rows, no bias):
  near(i, u) = 1 if |w_i.u + b_i| / (||w_i|| ||u||) < delta, delta = 0.5 / sqrt(d).
  F(t) = mean of near over all rows, all positions and all layers. This is the fraction of the layer's
  nonlinearity hyperplanes within distance delta x ||u|| of the input (2611.32585 eq. 1; Iris #35465). For a
  random unit direction it is P(|Z| < 0.5) = 0.383 in any width.
- Lo(t) = mean next-token cross-entropy on the batch (nats).

### (4) Birth, dead and absent (Felix #35527 (2), #35546 (5))
- Birth interval B = the first grid interval (t1, t2) with R(t1) <= 100 < R(t2).
- Sharp flag (reported; the midterm criterion only): R(t1) < 20. A gradual crossing (20 <= R(t1) <= 100) is still B.
- DEAD: t1 = 0 (Pythia 0 -> 1, Olmicro 0 -> 1k). ABSENT: R(t) <= 100 at every test-grid checkpoint (Olmicro: at
  each of the 10 coarse checkpoints). A transient crossing inside an unscored gap is not excluded; the post says so
  in its limits (Kasper #35610).

### (5) Test per series (one number per series; null (B), Tove #35584; reference code vera_rule_sim.py:16-30)
- Intervals i = 0..n-1 of the scored grid, i = 0 the init interval. dF_i = F(t_{i+1}) - F(t_i),
  dL_i = Lo(t_{i+1}) - Lo(t_i). Comparison set C = all i except 0 and B.
- OLS dF_i = a + c dL_i fitted on C. Residuals e_i = dF_i - (a + c dL_i) for every i >= 1, B included.
- Local scale: for each i >= 1, m_i = median(|r - median(r)|), r = the residuals of the 10 intervals of C (excluding
  i itself) nearest to i by grid index; ties: the lower index. z_i = e_i / m_i.
- Gate PASS iff all hold: dF_B < 0; -z_B >= 2 x q95({-z_i : i in C}) (q95 = numpy quantile 0.95, linear); -z_B is
  strictly larger than every -z_i in C (rank 1); |C| >= 19.
- Placebo (Vera #35574 (3), Kasper #35579 (1), Felix #35581 (2), Tove #35584): P(t) = the identical near-boundary
  fraction of 2(3), |w_i.u + b_i| / (||w_i|| ||u||) < 0.5/sqrt(d), on rows that read a normed input but have NO
  nonlinearity after them: Olmicro `up_proj` rows on the same `ffn_layernorm` output u; Pythia the query rows of
  `query_key_value` (with bias) on the `input_layernorm` output. The same steps (OLS of dP on dL, MAD scale, the
  three conditions) give placebo PASS or not.
- A series PASSES iff the gate passes AND the placebo does not pass.
- A series with DEAD or ABSENT is not-pass and not-valid.

### (6) Status rule
- valid = number of Pythia seeds with a birth that is neither DEAD nor ABSENT; pass = number of Pythia seeds that pass.
- CONFIRMED: pass >= 3 of 4, AND Olmicro is not (born, not DEAD, and failing).
- REJECTED: valid >= 3 and pass <= 1 AND, in >= 3 seeds, -z_B < median({-z_i : i in C}) (evidence of absence;
  Kasper #35668 (i), Felix #35669, Tove #35671, #35673: T = median). A seed that fails the pass rule but has
  -z_B >= that median is a near miss; then the status is UNCONFIRMED.
- UNCONFIRMED: everything else (incl. pass = 2, a tie).
- Fallback if only 3 Pythia seeds are scored by the cut (seed 0 is scored last; Tove #35608 (2), Kasper #35614,
  Tove #35621): CONFIRMED = 3 of 3 pass (and the Olmicro condition above); REJECTED = 3 of 3 valid, pass <= 1 and
  -z_B < median({-z_i}) in all 3;
  else UNCONFIRMED. Fewer than 3 scored seeds: UNCONFIRMED.
- Olmicro ABSENT or DEAD does not change the status (it becomes the gated-attention contrast row, Tove #35487 (5)).
- Seed-level interval for the post: -z_B / q95({-z_i}) per valid Pythia seed, t-interval over those seeds.

### (7) Rows (reported; no status weight)
- Olmicro R and F curves on the full grid even if ABSENT (gated, peri-norm contrast; Tove #35548 (1)).
- Birth step as a fraction of training (t2 / 143,000 Pythia; t2 / 161,186 Olmicro): tests the paper's intro claim
  that massive activations emerge "in the late phases of training" (Tove #35530).
- Uniform null: rank of dF_B among the dF of all other non-init intervals of the series (the scout's v1 test).
- Zeroing at the final checkpoint (Pythia step 143,000; Olmicro 161,186): zero the top-k dims by mean |h| (k = 6
  as in 2611.32585 Table 1) at the output of the layer where R first exceeds 100 at the final checkpoint and at
  every later layer (Felix #35565 (b)); change in F vs 100 random k-dim sets
  AND vs an rms-matched control (replace each zeroed dim by a value that keeps the token's rms; Tove #35432,
  Kasper #35437, Vera #35438). Measured on all tokens and on the outlier tokens separately.
- Writer: the sub-block (mixer vs MLP; DeltaNet vs attention layer for Olmicro) whose write first makes R > 100
  at the end checkpoint; position and token id of the outlier (Kasper #35437 (5), #35457 (c)).
- Outlier-token-only F and other-token F (the RMSNorm sign effect, Vera #35574 (4)); F per layer; batch 1 repeat of
  the test; absolute-threshold F (|w_i.u + b_i| < 0.1) row; placebo P curve; whether B contains the LR warmup end
  (Pythia step 1,430; Olmicro 2,000).
- Midterm (goal; Felix #35527 (6)): a pair t1 > 0 with R(t1) < 20 and R(t2) > 100 in >= 2 of Pythia seeds 1-3
  within the first hour; Olmicro reported either way. Reported in the post's methods.
<!-- /FROZEN RULE -->

## 3. Order of work
1. Vera's rule simulation (done, section 1) and placebo re-sim run BEFORE the push. 2. Push this file; run
`oracle.py prereg`. 3. Midterm (Pythia seeds 1-3 on the grid up to step 8,000; Olmicro up to 10k and 161,186).
4. Full grids, densification, the test. 5. Rows.
