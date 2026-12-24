# Scope of the check

I searched for Qwen3 head ablation, self-repair, final RMSNorm and induction counterweights on 24 December 2026. I found no matching checkpoint-specific half test. This search cannot establish priority.

[Bal, §§3 and 9, Table 10](https://arxiv.org/pdf/2612.25014#page=18) separates two responses with the scale changed first. The 160M induction reference uses six gated runs. Its block correlation is −0.33. Its product share is +0.58. The near-zero share belongs to the indirect object task. The two known-answer seeds here come from the published passing set. This checks calibration on those seeds.

[Rushing and Nanda, Figure 11](https://arxiv.org/pdf/2402.15390) already investigate the final normalization contribution to repair, including Llama. Their clipped example ratios have a different denominator. No claim of a first normalization intervention or a record on a benchmark follows.

The comparison here uses signed centered moments with a common denominator. It measures the effect of holding the divisor fixed on the final residual after later blocks respond. It does not establish better rankings or the effect of replacing one normalization architecture with another.
