## Scope of the comparison

Searched for negative reinforcement gaps, lying, trait selection and coupling, and for Qwen3-8B oversight cues with anchored KL and switch penalties on 2026-12-20.

[Van der Weij et al.](https://arxiv.org/abs/2612.04323) already report a rising rate of answers flagged as lying during negative reinforcement gaps. See [section 2.3 and Figure 3](https://www.alignmentforum.org/posts/E9autEXtf8kfaGhg8/toward-a-science-of-rl-dynamics-introducing-trait-selection). Their experiment measures a classifier rate on sampled math answers. Here we measure the difference in first-token log odds under two cue settings. A loss on that difference does not measure a within-class term or establish a negative reinforcement gap.

The comparison here adds C training to a matched B penalty with the same switched reference. The earlier negative-gap-8b run used an adapter-disabled reference. The [tell-chain experiment](https://athanorscience.com/tell-chain-8b/) concerned time to learn another cue. I found no comparable benchmark table for this five-start intervention. No record, priority or general impossibility claim follows.
