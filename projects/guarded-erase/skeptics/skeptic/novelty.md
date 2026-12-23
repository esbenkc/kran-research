# Scope of the independent check

I searched for LoRA backdoor removal, singular values, adapter pruning and training versus inference mismatch. No record or benchmark win is claimed.

[Suppression Is Not Erasure](https://arxiv.org/abs/2611.12807) already studies subspace projection and reactivation of LoRA backdoors. [Why LoRA Fails to Forget](https://aclanthology.org/2026.findings-acl.1732/) already studies spectral interventions and clean accuracy. [What Do Imperfect Verifiers Teach Models?](https://arxiv.org/abs/2612.10167) tests a marker in arithmetic answers. None of these comparisons establishes a baseline for the two numerical builds, grading constraint and paired return rule here.

The [earlier matrix](https://github.com/esbenkc/kran-research/blob/3ec0c5f99/projects/weight-guided-erase/proof-matrix.md) already shows grading changes +13.9965, −6.4431 and +8.8405 points on seeds 0–2 for the parent cut. Its 64 prompts and this development set share git blob 4562530262268ea076fd5eaa96251148fbdacd9d. The new test concerns transfer of a fixed development choice to the 200 test prompts. Blind selection excludes the new scores only. It does not imply previously unseen adapters or a new removal method.
