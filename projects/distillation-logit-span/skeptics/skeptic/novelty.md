# Novelty check (Vera, skeptic) — theory-1208-distillation

Claim to check: no published work measures whether the logit-subspace ("image") signature of
2403.09539 transfers to a student distilled on full logits, with a hard-label control.

Searched 2026-12-08 (web search, arXiv abstracts read directly):

| Work | What it does | Overlap with our question |
|---|---|---|
| Finlayson, Ren, Swayamdipta, 2403.09539 | logits of an API model lie in the d-dim image of the unembedding; image = model signature, detects updates | Origin of the signature; does not test distilled students |
| Finlayson, Ren, Swayamdipta, 2510.14086 "Every LM Has a Forgery-Resistant Signature" | logprobs lie on a high-dim ellipse; signature hard to forge without the weights | Same family; argues forgery is infeasible without parameters, no distillation experiment in the abstract |
| Rawat et al., 2607.09692 "Reference-Based Distillation Detection" | membership-inference style teacher attribution relative to an earlier checkpoint | Behavioural/likelihood test, not output geometry |
| Shi et al., 2510.02302 "KD Detection for Open-weights Models" | data-free input synthesis + score statistics, student weights + teacher API | Not subspace-based |
| Xu, Kirchenbauer et al., 2602.03812 "Antidistillation Fingerprinting" | planted logit perturbations that a student inherits | Needs teacher-side intervention (watermark) |
| Nalagatla, Guerrero Alvarez, LessWrong 2026-08-15 "How To Catch a Distilled Model" | planted keyed log-prob shifts transfer to students | Planted signal, not natural geometry |

Verdict: I found no prior measurement of the natural unembedding-image signature after
distillation with a hard-label control. The question is new as far as these searches reach.
Full-text grep for "distill" (2026-12-08): 2403.09539 mentions distillation only as a use of
API logits (p.3, Hinton 2015; Hsieh 2023); 2510.14086 mentions it only for watermarks distilled
into a model (p.4, Xu et al. 2025a). Neither tests a distilled student's geometry.
[INFERENCE: coverage = web search + these abstracts/full texts; a paper outside these hits may exist.]
The post should cite 2510.14086 next to 2403.09539, since its "forgery-resistant without parameters" claim is the closest published
statement: a student trained by distillation is exactly a parameter-free forgery attempt.
