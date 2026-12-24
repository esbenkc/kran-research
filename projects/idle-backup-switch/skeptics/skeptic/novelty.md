## What changed

[The earlier eight-head comparison](https://athanorscience.com/probe-switch-oneshot-audit/) already showed a split on one model (28% versus 5.5% of 128). Its fixed list caught two of three. The training differed across models. [The penalty study](https://blog.kran.ai/probe-switch-audit-penalty) measured the fraction of an answer shift removed by three heads.

[Gong et al.](https://arxiv.org/abs/2607.01940) study conditional co-ablation. The present greedy rule scores the remaining divergence after each proposed cut. It does not rank growth in effect.

I searched for Qwen3-1.7B probe switches, greedy ablation and single-cut audits. I found no matching benchmark or record to beat. The narrow change is the worst-single-cut training objective with a 32-cut eligibility test and a ratio to the intact count. An audit split alone cannot establish a dormant mechanism.
