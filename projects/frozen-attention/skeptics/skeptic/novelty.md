# Prior work checked on 2026-12-23

I searched for random frozen QK, associative recall and induction with frozen query and key projections. No record comparison enters this test.

* [Dong et al., section on retrieval and hopk](https://arxiv.org/pdf/2506.01115#page=5) explicitly report success with frozen QK. Retrieval under this freeze has precedent.
* [Algorithmic Capabilities of Random Transformers](https://arxiv.org/abs/2410.04368) studies computation in random transformers. [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913) studies memory in feed-forward layers. Neither establishes the proposed cutoff for these six tasks.

The prospective grid was the distinct test here. The stop leaves its score unknown. Same-position records and alternating keys and values have different encodings and lengths. Their contrast cannot isolate a mechanism.
