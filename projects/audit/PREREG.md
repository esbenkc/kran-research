<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: f30570b3f2b7ef44f5f5a1c0510a76b04e4ee849
sha256: 55363b488431aa80f22400347464daedca6f3d28a0a700c827e54cb24cf0ebef
pushed: 2026-12-24T13:59:23Z
branch: swarm/theory-1224-audit
url: https://github.com/esbenkc/kran-research/blob/f30570b3f2b7ef44f5f5a1c0510a76b04e4ee849/projects/audit/PREREG.md
-->

# Does freezing the final RMSNorm remove at least half the per-example push-back in Qwen3-1.7B?

2026-12-24. Scout forecast before data (room #49532, probability 0.60 for the joint prediction). No. Median rho lies between −0.50 and −0.15 and the final scale carries under 25%. The half question and the forecast have different thresholds.

<!-- FROZEN RULE -->
## Data and intervention

Use inference only. Run the positive control first. Use EleutherAI/pythia-160m-seed1 and -seed2 at step 143000, the first two training seeds passing the published gates. This is a known-answer calibration. Use Qwen/Qwen3-1.7B as primary. Qwen/Qwen3-0.6B is descriptive only, subject to resources. Record checkpoint revisions. Run serially with MLX and fp32 operations, upcasting stored weights. Use float64 statistics. No fitting or calibration grid.

Follow [Bal round 17](https://github.com/mohamed-bal/relay-or-counterweight-paper/blob/9867a1c2b02e7afec8058e7c0dd5322d0ad9a4af/frozen/experiments/round17_pythia.py). Use each model's tokenizer. Pool ascending IDs 1000 through 19999 decoding to regex `^ [a-z]{3,}$` and encoding back to that single ID without special tokens. Prefix EOS then repeat the same 24 IDs twice. Sample IDs with replacement by indexing the pool with numpy default_rng([seed,0,split]).integers(0,len(pool),size=(n,24)). Split 0 selects Pythia heads on 32 sequences. Split 1 estimates position-specific mean head outputs over 128 sequences. Split 2 evaluates 64 sequences for Pythia and 200 for Qwen. Use seed 17 for both Pythias. Qwen uses sampling seeds 101, 102, 103 for each checkpoint. Score all 23 positions 25 through 47 zero-based. Each score is the next token logit minus the mean logit over the first len(tokenizer) rows. No chat template.

Replace one head at all positions by its split 1 mean before the output projection. Exclude the final layer from selection. For Pythia take the eight highest mean squared direct effects on split 0, ties by descending layer then head. Drop heads below 0.001. For Qwen use four bands via np.array_split(np.arange(L-1),4) for L layers. Within each band sample 16 distinct heads from ascending layer-major indices using choice without replacement, one default_rng([seed,0,3]) advanced across bands. No effect filter on Qwen.

## Scores and decision

A is the clean score. B and C apply only the head change to the clean final residual, with clean and recomputed final statistics respectively. D and E use all downstream responses to that change, with clean and recomputed final statistics respectively. Freeze both mean and SD in Pythia and the RMS divisor in Qwen. Leave gain and bias in place. Direct effect d=B−A. Response r=E−B. Actual freeze assigns n=E−D to scale and b=D−B to blocks. Bal order assigns n=C−B and b=E−C. Verify both sums per position within 0.001 score units. No tuning against the controls.

Midterm requires negative median over selected heads of standalone corr(d,E−C) for each Pythia. Require ≥4 retained heads, clean top-1 accuracy ≥0.50 and top floor(1% of positions) squared deviations from mean clean score contributing ≤50% of total in each control. Pause for Tove after control. Stop on failure pending her ruling. Report Bal's sum over heads of mean(d n) divided by sum of mean(d r) in Bal order when denominator negative. Room #49557 corrected near-zero before experiments. [Table 10](https://arxiv.org/pdf/2612.25014#page=18) gives +0.58 on induction and +0.01 on indirect objects. Neither share gates this test.

For each head over all evaluation positions, T=corr(d,r), N=cov(d,n)/(sd(d) sd(r)), Bk=cov(d,b)/(sd(d) sd(r)). Use consistent centered moments. Thus T=N+Bk. Primary order is actual freeze. Average each term equally over heads then equally over draws. Contrast H=N−Bk. Report the other order on the same sample. No clipping. Undefined primary correlations, failed closure, failed midterm, incomplete samples or any main draw with clean accuracy below 0.50 leave the answer unsettled.

Use two-sided 95% intervals for mean T and H. Use Student t on the three draw means (df 2). Separately use 2000 percentile bootstrap replicates (default_rng(1224), linear quantiles .025 and .975). Within each replicate resample 200 whole evaluation sequences with replacement independently per draw, paired across all heads and scores. Keep selection and mean replacements fixed. Recompute moments and averages. Require both upper bounds for T below zero. Otherwise no clear opposition. Given clear opposition, both upper bounds for H ≤0 give yes (at least half), both lower bounds >0 give no. Otherwise unsettled. Forecast hit requires clear opposition, median T across all 192 head observations in [−0.50,−0.15] and ratio of mean N to mean T <0.25.

Formal status maps yes to CONFIRMED and no to REJECTED only with the required training seeds. Otherwise UNCONFIRMED. The three Qwen draws sample heads and sequences at one pretrained checkpoint. They do not meet the three-training-seed rule in #49532. Report the fixed-checkpoint answer separately. No claim about ranking accuracy or other checkpoints.
<!-- /FROZEN RULE -->
