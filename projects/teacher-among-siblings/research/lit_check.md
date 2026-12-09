# Literature check: teacher attribution of a logit-distilled LLM via logit subspace

Our test: Qwen2.5-0.5B is logit-distilled on full Qwen3-0.6B logits (~0.2M tokens). The statistic scores each candidate by the column span of its unembedding (the "image", Finlayson et al.), weighted by that candidate's token probabilities. Same-tokenizer candidates include the siblings Qwen3-1.7B and Qwen3-4B. Question: does the true teacher rank first?

All facts below come from the full arXiv HTML text, fetched 2026-12-09, not from abstracts. `[ ]` marks LaTeX the HTML extraction dropped. In quotes, "…" means elision. `[INFERENCE]` marks my own reading, which the paper does not state.

---

## 1. Shi, Zheng, Song, Yeh — *Knowledge Distillation Detection for Open-weights Models* — arXiv 2510.02302 (v1, 2 Oct 2025; NeurIPS 2025)

**Modalities: no LLM experiments.** The paper covers image classification and text-to-image only.
- §1: "We conduct extensive experiments on both image classification and text-to-image generation tasks."
- §6: "Looking ahead, extending the framework to free-form inputs in diffusion and large language models represents a promising next step"
- The NeurIPS checklist (item 16) says the core method "does not involve LLMs as any important, original, or non-standard components."

**Candidate-set framing: a set of candidate teachers (multiple choice).** The binary version appears only as an extension.
- §1: "we also consider formulating the problem in a multiple-choice setting: given a student model and a set of candidate teachers, predict which teacher was used for distillation."
- §4: "the goal of distillation detection is to identify which teacher model, from a set [ ], was used to distill the student." The decision is an argmax of the score (Eq. 3).
- §5.3 tests the binary version: an HSIC p-value on text-to-image, with each student paired with its true teacher and 2 random candidates. Result: 0.86 accuracy, 0.91 AUC.

**Same-family siblings among candidates: partly.**
- §5.1, ImageNet: "we consider three architectures: ResNet-18 [19], ResNet-50 [19], and ResNeXt-50 [51]." Every teacher is a candidate for every student (3×3 grid). ResNet-18 and ResNet-50 are same-family, different-depth siblings, and ResNeXt-50 is a close relative. The teachers are separate torchvision models trained independently, not co-distilled.
- §5.1, CIFAR-10: four distinct architectures (ResNet-18, DLA, DPN-92, DenseNet-121), each trained from scratch.
- §5.2, text-to-image: the teachers are SD-v2.1, SDXL and PixArt (students: BK-SDM-v2, AMD, DMD2, SDXL-Lightning). **There is no SD 1.4 vs 1.5 comparison.** SD-v2.1 and SDXL are the only same-brand pair, and their architectures differ.
- App. A1 reports a sibling-related failure: "for harder cases, such as RN18 students distilled from RN50 or RNXt50, both our method and the baseline tend to incorrectly identify the teacher as RN18." The candidate that shares the student's architecture wins.

**Score: output-based. No logit-subspace geometry.**
- §4.2, point-wise score for classification: "we choose the pairwise score to be computed using the KL divergence between the teacher and student's output" on synthetic, student-confident inputs.
- §4.2, set-level score: "Aligned Cosine Similarity (ACS) [17], which computes the average cosine similarity between linearly projected student and teacher logits across a set of inputs." The projection is an SVD/orthogonal Procrustes map, not an unembedding span.
- §4.3, text-to-image: "we choose to compute pairwise score using LPIPS [62]", plus CKA on CLIP embeddings. The prompt is the empty string.

**Accuracy (Acc/AUC; averages over input sizes 1–100):**

| Setting | Chance | Method | Avg Acc/AUC | Best Acc/AUC |
|---|---|---|---|---|
| CIFAR-10 (Tab. 1) | 1/4 | Ours-KL | 0.81/0.89 | 0.87/0.94 at n=50–100 |
| CIFAR-10 (Tab. 1) | 1/4 | Ours-ACS | 0.83/0.75 | — |
| ImageNet (Tab. 2) | 1/3 | Ours-KL | 0.65/0.86 | 0.75/0.92 at n=100 |
| ImageNet (Tab. 2) | 1/3 | Ours-ACS | 0.67/0.74 | — |
| Text-to-image (Tab. 3) | 1/3 | Ours-LPIPS | 0.96/1.00 | 1.00/1.00 at n≥50 |

- Abstract: the gains over the strongest baselines are +59.6% (CIFAR-10), +71.2% (ImageNet) and +20.0% (text-to-image).
- §5.3 / Fig. 3: detection fails when the distillation weight is small. The student–teacher score can then be "larger/comparable to those between the student and an independent model."

**Verdict:** This is the closest framing to ours: multiple-choice teacher ID from outputs, with some same-family candidates on ImageNet. But it has no LLMs and no logit-subspace statistic. Its siblings are independently trained, not co-distilled, and it fails exactly when the student shares a candidate's architecture.

---

## 2. Finlayson, Ren, Swayamdipta — *Logits of API-Protected LLMs Leak Proprietary Information* — arXiv 2403.09539 (v3, 8 Nov 2024; COLM 2024)

**Where the image is used as a model signature: §6, "Attributing model outputs and auditing model updates."**
- §6: "An LLM image can serve as an identifying signature for the model"
- §6, Fig. 5: "the logit output from a pythia-70m checkpoint lies uniquely in the checkpoint's image, and not in the image of the preceding or following checkpoints"
- §6: "it is possible to determine precisely which LLM produced a particular full-vocabulary output using only API access to a set of LLMs"
- The only experiment is Fig. 5: least-squares residuals of one pythia-70m output against images of Pythia checkpoints. There are no candidate sets of different-size siblings and no accuracy table.

**Fine-tuned or distilled models sharing or not sharing the image: fine-tuning only, and qualitatively.**
- §6, Table 2 maps changes to interpretations:

  | Observed change | Interpretation |
  |---|---|
  | Logit change, no image change | Hidden prompt change or partial finetune |
  | Low-rank image change | LoRA update |
  | Image change | Full finetune |

- §6: "Note that this test is one-sided, and malicious providers may slightly fine-tune an LLM to avoid detection."
- **Distillation is never analysed as an image-sharing relation.** Its one mention (§3) is as a motive for hiding logits: full outputs "can be used to distill models."
- The paper never considers whether a student's outputs lie in, or align with, the *teacher's* image. That is our test.

**Detecting model updates: yes, proposed in §6 and §7.1 (LoRA), not empirically validated.**
- §6: the image gives "granular information about updates to API-protected LLMs".
- §7.1: "It may be possible to detect these types of updates by collecting LLM outputs before ( ) and after ( ) the update"
- §7.1: "We leave it to future work to find an efficient algorithm for this decomposition."
- §5 also proposes monitoring changes in embedding size over time.

**Verdict:** Finlayson et al. use the image to identify *which model produced an output*: exact membership, one model, with Pythia checkpoints as the only test. They do not test attribution of a *different*, distilled model to its teacher's image.

---

## 3. Finlayson, Ren, Swayamdipta — *Every Language Model Has a Forgery-Resistant Signature* (ellipse) — arXiv 2510.14086 (v2, 2 Mar 2026)

**Fine-tuning or distillation survival: not tested.** The full text contains "fine-tun" 0 times. Its single "distill" mention is about watermarks distilled into models (§2.3).

**Sibling / adjacent-checkpoint discrimination: one adjacent checkpoint only.**
- §2.2 tests four unrelated models (Olmo 2 7B, Llama 3.1, Qwen 3 8B, gpt-oss) plus one adjacent checkpoint: "We also include the second-to-last Olmo 2 checkpoint (300) to compare with Olmo 2. We find that even in this case, the ellipse signature cleanly identifies the generating model."
- There are no same-family different-size siblings and no fine-tunes of a shared base.

**The authors state the signature is *not* robust to modification:**
- §5: "the ellipse signature does not have the desirable property of being difficult to remove (often a goal for model fingerprints), since modifying the model outputs or parameters erases the signature"
- §2.3: "we do not consider the ellipse signature itself to be a fingerprint because it lacks certain properties, namely robustness and stealthiness"
- App. B: the prior linear-signature work they cite is Yang & Wu 2407.01235 (see §8).

**Verdict:** This is exact-output authentication of a single model. By the authors' own account, fine-tuning or distillation would erase the signature. It has no bearing on teacher attribution beyond motivating the geometry.

---

## 4. Nikolić, Baluta, Saxena — *Model Provenance Testing for Large Language Models* — arXiv 2502.00706 (v2, 30 Oct 2025)

**What counts as a derivation: fine-tuning and light customization. Distillation is not considered.**
- §1: "Determine whether a target model has been derived from a foundational model by customizations such as fine-tuning."
- §2: "perform only fine-tuning or other light customization (mixture-of-experts, prompt engineering)"
- The word "distillation" never appears. The only "distil" strings are model names. distilgpt2 sits in the sub-1B list of Table 4 as a pre-trained / control model, i.e. it is treated as independent rather than derived.

**Statistic:** the greedy next-token match rate on random prompts, compared against control models with a z-test and Holm–Bonferroni correction.
- §3: "prompts on which the models produce the same output token".
- The method uses neither logits nor a subspace.

**Siblings: yes, as control and base models, not as distillation teachers.**
- App. C, Bench-A: "we purposefully included four pairs of architecturally similar models from Meta, Microsoft, Google, and AliBaba to evaluate our tester's ability to distinguish between closely related base models"
- The 1B–4B list in Table 4 is Bench-A [INFERENCE: the HTML table labels appear swapped; Table 1 fixes Bench-A at 1B–4B]. It contains:
  - Llama-3.2-1B-Instruct / Llama-3.2-3B-Instruct (same family, different size)
  - Phi-3-mini / phi-2
  - gemma-2b / gemma-2-2b
  - Qwen2-1.5B / Qwen2.5-1.5B-Instruct
  - deepseek-coder-1.3b, TinyLlama-1.1B
- §4.1: "we use the complete set of available pre-trained models from the benchmark as control models - 10 models for Bench-A and 57 for Bench-B"
- App. E, Table 8: the most similar pre-trained pairs in Bench-B are siblings, e.g. gpt2-large/gpt2-medium (0.64 token match) and pythia-410m-deduped/pythia-410m (0.62).

**Benchmark composition (Table 1):**

| Benchmark | Pre-trained | Derived | Total | Size | Construction | Ground truth |
|---|---|---|---|---|---|---|
| Bench-A | 10 | 100 | 100 | 1B–4B | manual | "higher" (HF `base_model:finetune` tag) |
| Bench-B | 57 | 383 | 531 | <1B | automatic | "lower" (naming/weight heuristics) |

- 148 Bench-B models are independent.
- Abstract: "90-95% precision and 80-90% recall".
- §4.2: precision falls as prompts increase because "it starts detecting similar models that not necessarily have provenance relation."

**Verdict:** This is derived-vs-unrelated testing of fine-tunes. Same-family base models appear only as controls or confounders. There is no distillation and no teacher ranking.

---

## 5. Au et al. — *DiSteal: Evaluating Unauthorised Distillation and Its Defences* — arXiv 2612.08698 (v1, 5 Dec 2026)

**Measures detectability: yes, as a binary per-pair test. It does not attribute a teacher among candidates.**
- Abstract: DiSteal "measures capability transfer alongside acquisition and training costs, teacher utility, teacher similarity, and detectability."
- §3.1 / §4 setups use one teacher per experiment: Llama-3-8B→Qwen2.5-1.5B, GPT-6-Astra→Qwen2.5-7B, and Qwen3-8B→Llama-3.2-1B/3B and Qwen3.5-2B.
- Distillation is text- or proxy-based: SFT, seq-KD, Proxy-KD (white-box *proxy* token distributions) and LoRD.

**Detection methods (App. B.3):**
1. **Fingerprint detection** for RGFP (red/green list) and ADFP. "we re-tokenize the suspect student's answers with the teacher's tokenizer, test the fraction of green-list tokens" with a one-sided binomial test, combined across seeds with Fisher's method.
2. **Behavioural detection.** §3.4 defines LTS as "the bag-of-words cosine similarity between a student answer and the undefended teacher answer to the same question". The suspect is compared with a non-distilled copy using a one-sided paired Wilcoxon test.
3. **Trace-rewrite** watermarking (§2.3).

**Results:**
- §4.2: "None of the 32 watermarked students is detected across all seeds, and their seed-averaged detection scores remain close to chance"
- §4.2: "By testing whether a student's answers are closer to the teacher's than those of an undistilled copy via LTS, we identify every distilled student at 50k tokens across all seeds." Paraphrase defences break this.
- §5: "We therefore distinguish transfer suppression, loss of teacher utility, and attribution when evaluating these interventions."

**Verdict:** DiSteal has detection but no candidate-teacher ranking, no sibling candidates, no logit distillation of the student on teacher logits, and no logit-subspace statistic.

---

## 6. Xu, Kirchenbauer, Savani, Trockman, Robey, Goldstein, Fang, Kolter — *Antidistillation Fingerprinting (ADFP)* — arXiv 2602.03812 (v2, 15 May 2026; ICML 2026)

**What is detected:** whether a suspect student was fine-tuned on outputs of a *fingerprinted* teacher.
- The teacher's logits are perturbed during generation toward keyed green-list tokens. ADFP selects these tokens with a proxy-model gradient so the student absorbs them (§4).
- Detection uses the average green-list token probability (GTP) of the student (§3).

**How:** a hypothesis test with a conservative Hoeffding p-value (§3, Lemma 3.1 / Thm 3.1).
- §3: "The fingerprint detection is done by a hypothesis test. Null hypothesis. The generation of the student model is independent of the key used to fingerprint the teacher."
- §3: "Using Hoeffding's inequality, we can derive a conservative [p]-value for the fingerprint detection."
- §5.1 setup: teacher DeepSeek-R1-Distill-Qwen-7B (or Qwen2.5-Coder-7B-Instruct); proxy Qwen2.5-3B; student Qwen2.5-3B or Llama-3.2-3B.

**Verdict:** This is a planted, keyed watermark with one teacher and a yes/no p-value. It has no candidate set and no siblings, and it needs the teacher owner to act *before* distillation. That is a different threat model from ours, which needs no planting. DiSteal (§5) found ADFP and RGFP undetectable in its students.

---

## 7. Qwen Team — *Qwen3 Technical Report* — arXiv 2505.09388 (May 2025)

**Verified: Qwen3-0.6B, 1.7B and 4B were post-trained by strong-to-weak distillation from larger Qwen3 models, with an off-policy phase and an on-policy logit-KL phase.**
- §4.5: the pipeline covers "5 dense models (Qwen3-0.6B, 1.7B, 4B, 8B, and 14B) and one MoE model (Qwen3-30B-A3B)."
- §4.5, off-policy phase: "we combine the outputs of teacher models generated with both /think and /no_think modes for response distillation." This is response/text distillation. The off-policy teachers are not named; they are "teacher models" [INFERENCE: the flagship models].
- §4.5, on-policy phase: "The student model is then fine-tuned by aligning its logits with those of a teacher model (Qwen3-32B or Qwen3-235B-A22B) to minimize the KL divergence."
- §4 intro: "directly distilling the output logits from teacher models into lightweight student models can effectively enhance their performance"
- §1: "For smaller models, we use strong-to-weak distillation, leveraging both off-policy and on-policy knowledge transfer from larger models".
- Table 1: Qwen3-0.6B, 1.7B and 4B all have "Tie Embedding: Yes", so each candidate's unembedding is its input embedding.
- §2: all Qwen3 models use Qwen's BBPE tokenizer "with a vocabulary size of 151,669".

**Consequence for us [INFERENCE]:** the "siblings" Qwen3-1.7B and Qwen3-4B are not independent candidates. They are **co-students of the same Qwen3-32B / 235B-A22B teacher logits**, as is the true teacher Qwen3-0.6B. Their output distributions are correlated by construction, which makes discriminating among them harder than the independent-teacher candidate sets used in §1, §9 and §8.

### 7b. Qwen2.5 Technical Report — arXiv 2412.15115 (Dec 2024)

Added on request: was Qwen2.5-0.5B(-Instruct) distilled from a larger Qwen2.5?

**No distillation is described.** The word "distill" appears **0 times** in the full report, and the report gives no size-specific recipe for 0.5B.

Larger *Qwen2* models (the previous generation, not Qwen2.5) supplied synthetic data and filtering for every size:
- §3.1, synthetic data: "To generate high-quality synthetic data, particularly in mathematics, code, and knowledge domains, we leverage both Qwen2-72B-Instruct … and Qwen2-Math-72B-Instruct".
- §3.1, filtering: "We leverage Qwen2-Instruct models as data quality filters".
- §3.1, data mixing: "we employ Qwen2-Instruct models to classify and balance content across different domains".
- §4.1, SFT: "We introduce the chain-of-thought data of Qwen2.5-Math" and "we incorporate the instruction tuning data of Qwen2.5-Coder". The generator of that data is not specified for the 0.5B model.
- §2 / Table 1: the 0.5B model has "Tie Embedding: Yes", and the tokenizer has "151,643 regular tokens", the same BBPE family as Qwen3.

**Verdict:** Qwen2.5-0.5B was trained partly on data generated by Qwen2-72B-Instruct-class models. It was not logit-distilled from a larger Qwen2.5 (or Qwen3). [INFERENCE] The student therefore starts with Qwen-lineage similarity to every Qwen3 candidate, so a pre-distillation baseline (the reference-model idea in §9) is needed.

---

## 8. Web/arXiv sweep (2024–2026): teacher ID, logit-subspace attribution, LLM distillation detection

Searches: arXiv, the web, and Semantic Scholar via general search. Each hit below was read in full HTML.

| ID (date) | What it does | Logits/probs? | Ranks true teacher vs same-family siblings? |
|---|---|---|---|
| **2502.06659** Wadhwa et al., *Who Taught You That?* (v2 20 May 2025) | Teacher attribution among a candidate set from student text (PoS templates + logistic regression). | No (text). Perplexity is a rejected baseline. | **Partly: siblings are in the pool.** §2: "a teacher set = { Llama3-8B, Llama3-70B, Mistral-7B, Mixtral, Gemma2-9B }". Students are GPT-2 and Olmo-1B, SFT on teacher outputs. Tab. 2 accuracy 0.43–0.74 (chance 0.2). In Tab. 1 the sibling Llama-70B out-scores the true teacher Llama8B on OBQA (see §11). |
| **2607.09692** Rawat et al., *Reference-Based Distillation Detection in LLMs* (19 Jun 2026) | Teacher ID among candidates with a reference-normalized likelihood. | Yes (student and reference logits). | No: the candidates are from distinct families (see §9). |
| **2609.32749** *Retrospective Distillation Attribution via Normalized Response Similarity* (SCOUT) (26 Sep 2026) | Output-only syntactic-pattern attribution. Works after post-training and needs no reference checkpoint. | No (text). §Abstract: "without model weights, token likelihoods, or historical checkpoints". | **Yes, as a stress test** (App. D.2, Tab. 18; details below). |
| **2510.02302** Shi et al. (2 Oct 2025) | See §1. | Yes (KL / ACS on logits). | ResNet-family siblings on ImageNet; no LLMs. |
| **2407.01235** Yang & Wu, *A Fingerprint for Large Language Models* (v1 Jul 2024; v2 7 Dec 2025) | **Logit-subspace attribution of derived models** (details below). | Yes: the image / output span. | Only the self vs 5 Llama-family models. **No distillation** ("distil" 0 hits). |
| **2502.12150** Sun et al., *Idiosyncrasies in LLMs* (v2 16 Jun 2025) | Classifies which LLM wrote a text (fine-tuned text embedders); details below. | No (text). | Not distillation attribution. Within-family Qwen2.5 *sources* are separable (59.8%, 4-way). |
| **2501.12619** Lee et al., *Quantification of LLM Distillation* (v3 17 Feb 2025) | Distillation *degree* via identity-cognition contradictions (ICE) and response similarity to GPT-4o (RSE). | No. | No candidate-teacher ranking. |
| **2610.12137** *Poster: A Preliminary Study of LLM Distillation Inference* (8 Oct 2026) | Binary distillation inference with shadow models and a calibrated p-value. Teacher Qwen2.5-7B, suspects Llama-3.2-3B. | Uses teacher-trace likelihood. | No: one teacher. Abstract: existing methods "report a score or ranking over a candidate pool", whereas this work tests a single pair. |
| **2610.37266** *Watermark Basins: Black-Box Detection of Distilled LLMs* (27 Oct 2026) | Planted-watermark detection via gradient "basin" alignment. Abstract: "detects 79% of distilled models at [1]-gram" at 0.1% FPR. | No (API text). | No: keyed watermark, binary. |
| **2510.16968** Li et al., *Detecting KD via MoE Expert Signatures* (Shadow-MoE) (19 Oct 2025) | KD detection from MoE routing patterns (real or shadow), pairwise classification. | No. | No sibling ranking. |
| **2602.00772** *Provable Model Provenance Set (MPS)* (31 Jan 2026) | Builds a confidence *set* of provenance models from a candidate pool (details below). | Output similarity. | Same-family confusion handled by enlarging the set, not by ranking. |
| **2404.04671** *PhyloLM* (ICLR 2025; v. 8 Dec 2025) | Phylogenetic distance over output tokens builds LLM dendrograms (111 open + 45 closed models). | Token outputs. | Not teacher attribution; "distill" 0 hits. |

**Details for selected rows:**
- **SCOUT (2609.32749), App. D.2, Tab. 18.** The pool is enlarged with six R1-derived "source relatives" (R1-Distill-Qwen-1.5B/7B/14B/32B, R1-Distill-Llama-8B/70B, s1.1-32B). These are **co-students of the same teacher**, the analogue of our Qwen3 siblings. Selections of the true teacher, DeepSeek-R1, out of 7 suspects:

  | Method | Original 10-candidate pool | Expanded 16-candidate pool |
  |---|---|---|
  | SCOUT | 7/7 | 1/7 |
  | PoS templates | 5/7 | 1/7 |
  | LLM judges | 6–7/7 | 1/7 |
  | Reference-based DistillDetect | 7/7 | **6/7** |

  The paper concludes: "selecting DeepSeek-R1 from current outputs is highly sensitive to close source relatives".
- **Yang & Wu (2407.01235).**
  - Abstract: "the first determines whether suspect outputs lie within the victim's subspace … the second reconstructs a joint subspace to detect models modified via parameter-efficient fine-tuning (PEFT)."
  - Experiments use Gemma with LoRA/QLoRA, plus Gemma-2.
  - Case Study: "five Llama-family models sharing same architectures … our metric consistently identifies each model as most compatible with itself".
- **Idiosyncrasies (2502.12150).**
  - §2.1: "Within the same model family, we obtain a non-trivial 59.8% accuracy across 4 model sizes in Qwen-2.5 series" (7B/14B/32B/72B, Tab. 2).
  - §4: SFT on one teacher's responses propagates its idiosyncrasies (98.9% separable).
  - §6 lists distillation only as future work: "It is interesting to examine how these idiosyncrasies relate to model distillation".
- **MPS (2602.00772).** It notes that when "multiple non-provenance candidates form the same family as the true parent, MPS tends to include more likely candidates in predicted set". Derivations come from HF `finetune` tags and include KD.

**No hit found** (a, b or c) that does any of the following:
1. Uses the **unembedding column span / logit subspace** to attribute a **distilled** student, whose own unembedding differs from the teacher's, to its teacher.
2. Studies **full-logit (KL) distillation** of the student specifically. All LLM attribution papers use SFT on teacher text; DiSteal's Proxy-KD uses a proxy's distributions.
3. Ranks a true teacher against **its own same-family, different-size siblings** under logit distillation. The nearest results are Wadhwa's text-level pool containing Llama3-8B/70B, and SCOUT's co-student stress test.

Searches for "softmax bottleneck"/"logit subspace" + distillation attribution returned only Finlayson 2403.09539, Yang & Wu 2407.01235 and unrelated work (e.g. 2510.24966 on low-rank logit sequences; 2603.10145 on the LM head as a gradient bottleneck). Neither of the unrelated papers attributes models.

---

## 9. Rawat, Chen, Anand, Duan, Rotsted, Min — *Reference-Based Distillation Detection in LLMs* — arXiv 2607.09692 (v1, 19 Jun 2026)

**Teacher attribution among several candidate teachers: yes, with LLMs.**
- §3: "Given a subject model and candidate teachers [ ], our goal is to determine whether [ ] was distilled from any teacher in [ ], and if so, identify the teacher." The paper assumes at most one teacher.

**Distillation type: SFT on teacher text, not logits.**
- §3: "We consider supervised fine-tuning (SFT)-based distillation". The paper calls this "single-teacher, SFT-style final-stage distillation" (§4 Disclaimer).

**Statistic: a reference-normalized likelihood (reference-based membership inference).**
- §3.1: the student's average token NLL on each candidate teacher's outputs is calibrated against a reference model (the pre-distillation base or an earlier-generation checkpoint): "This measures how much better the student explains a candidate teacher's output relative to the reference."
- The detector needs logits of the student and the reference: "We assume the detector has logits access to [S] and [R], but not to the prompts or templates".
- Significance (§3.3): a per-probe top-1 exact binomial test for identification, and a margin t-test or Wilcoxon with Bonferroni correction for detection.

**Candidate sets and siblings:**
- §4.1 controlled setup: students Llama-3.2-3B-Instruct, Gemma-3-4B-PT, Qwen2.5-1.5B and Qwen2.5-3B, distilled from Qwen3-8B, Llama-3.3-70B-Instruct or GPT-OSS-120B; Gemma-3-27B-IT is added as a candidate ("a four-way classification task").
  - The four candidates come from **four different families**, with **no same-family sibling of the true teacher**. [Note: this includes Qwen2.5 students with a Qwen3 teacher, the same family pairing as ours.]
  - Teacher pairs were chosen "from distinct U.S.-organization model families".
- §4.1 real-world setup: a 10-candidate pool (Claude Opus 4.5, Opus 4.6, Claude 3.5 Sonnet, DeepSeek R1, GPT-OSS-120B, Gemma-3-27B-it, Llama-3.3-70B-Instruct, QwQ-32B-Preview, o1, o3).
  - The pool contains intra-vendor siblings (o1/o3, three Claudes), but the true teacher is always DeepSeek-R1, which has no sibling in the pool.
  - §7: "excluding near-variants of the target itself to avoid trivial same-family matches."
  - §3.3 acknowledges the issue without testing it: requiring cross-prompt agreement "makes the call teacher-specific rather than family-generic."

**Results:**
- Tab. 1, controlled: 100/100, 100/100 and 100/99.9 (aggregate / per-sample) for the three teachers.
- §4.2: the signal emerges "after just 32 examples".
- Tab. 4, real-world: 7/7 students with the true teacher among 10 candidates.
- §4.3: accuracy "collapses to zero" when R1's reasoning traces are hidden.
- SCOUT (2609.32749, App. D.2) later showed this method keeps 6/7 when R1's co-students are added to the pool.

**Verdict:** This is the strongest LLM teacher-ID result. Its distillation is text/SFT, its statistic is reference-normalized NLL rather than the logit subspace, and it never ranks a true teacher against its own same-family, different-size siblings.

**Authors and the "in isolation" setting (added on request).**
- Authors: Rajat Rawat, Sizhe Chen, Akshay Anand, Michael Duan, Bob Rotsted and Sewon Min.
  - Affiliations: UC Berkeley; Duan is at USC; Rotsted is at OpenAI.
- Abstract: "while identifying a teacher model from a student in isolation is highly challenging, it becomes tractable in a reference-based setting".
- §3 defines "in isolation" as absolute scoring: "detect distillation in an absolute sense: scoring candidate teacher outputs directly under [S] … without any point of comparison. We find this unreliable."
- Tab. 1 shows non-reference logit baselines failing:

  | Non-reference baseline | Llama-3.3-70B teacher | Qwen-3-8B teacher | GPT-OSS-120B teacher |
  |---|---|---|---|
  | Raw likelihood (Agg.) | 28.6 | 0.0 | 0.0 |
  | ZLIB (Agg.) | 100 | 0.0 | 0.0 |

- **Is our setting their "in isolation" setting? [INFERENCE] Yes.** Our statistic scores candidates from the distilled student's logits alone. It does not subtract the pre-distillation Qwen2.5-0.5B, which is their reference R.
  - Two things differ. First, they score teacher-generated *text* by student NLL, while we project the student's *logits* onto each candidate's unembedding span. Second, their students are SFT-distilled, while ours is logit-distilled.
  - We do hold the pre-distillation student. A reference-subtracted variant of our statistic (score(student) − score(base Qwen2.5-0.5B)) would be the direct analogue of their fix.

---

## 10. Nalagatla & Guerrero Alvarez — *How To Catch a Distilled Model* — LessWrong, 15 Aug 2026 (MATS)

Source: lesswrong.com/posts/8peYRGxHtmYsTe6Le (read in full via the greaterwrong mirror).

**What it plants: a keyed, activation-conditioned log-prob shift**, via LoRA (rank 16) with a KL-to-original regularizer.
- The authors pick the top-k MLP neurons of the teacher (activation rate 1–50%).
- Each neuron gets a SHA-256 key mapped to ±1 shifts on 256 random tokens: "Each top-k neuron activation corresponds to the respective k fingerprint that, in turn, triggers a log prob shift in the 256 chosen tokens."
- Setup: "Teacher model: Qwen2.5-7B. Student model: Qwen2.5-1.5B. Dataset used throughout the experiment: PG-19".

**How it detects:** the feature-conditioned change in the suspect's log-probs on the signature tokens is compared with the clean teacher, then against 1,000 random-key nulls, using a one-sided Gaussian p-value.
- Log-prob-distilled students: "Only the student distilled from the fingerprinted teacher crosses the threshold among the operational suspect models." The suspect set is shown only in a figure, and the text does not enumerate it.
- Hard-label students are weaker: raw z=2.273, p=0.0115; reference-subtracted z=1.811, p=0.035. Neither crosses their threshold.

**Sibling teachers: not tested.**
- It is a single fingerprinted teacher with a yes/no test.
- The text names no sibling-teacher candidates: "More experiments will be pursued with different families and model sizes".

**Verdict:** This is planted-fingerprint detection, closer to ADFP (§6) than to our passive logit-subspace attribution. It has no candidate ranking and no siblings.

---

## 11. Wadhwa, Shaib, Amir, Wallace (Northeastern) — *Who Taught You That? Tracing Teachers in Model Distillation* — arXiv 2502.06659 (v1 Feb 2025; v2 20 May 2025)

**Candidate teacher set: yes, closed-set, 5-way.**
- §2: "We assume a finite set of candidate teacher models, which we treat as blackboxes."
- §2: students are "fine-tuned GPT-2 … and Olmo-1B … as student models ( ) and a teacher set = { Llama3-8B, Llama3-70B, Mistral-7B, Mixtral, Gemma2-9B }".
- **Same-family siblings are in the pool: Llama3-8B vs Llama3-70B (same family, different size) and Mistral-7B vs Mixtral.**
- Distillation is SFT on teacher-generated text for summarization (CNN-DM, Rotten Tomatoes, PubMed), QA with reasoning chains (OBQA, CSQA, QuaRel) and Alpaca (§2).

**Features:**
- (i) teacher perplexity of student outputs;
- (ii) similarity: BoW cosine and BERTScore (§3.1);
- (iii) n-grams and **PoS templates** (the 50 most common length-4 PoS patterns) with logistic regression; BERT classifiers are also tried (§3.2).

**Uses logits? Only as the rejected teacher-perplexity baseline.** The proposed method is purely lexical/syntactic.
- §1: "such teacher perplexities are insufficient to reliably pick a teacher from a candidate set."
- §3, Fig. 2: "Gemma assigns much higher perplexities to summaries produced by a model distilled from its own outputs".

**Accuracy:** Tab. 2, PoS templates (5-way, chance 0.2):
- GPT-2 student: 0.51–0.71 across datasets (Alpaca 0.55).
- Olmo-1B student: 0.43–0.74.
- n-grams score 0.42–0.68 and BERT 0.31–0.65.
- §5: "far from perfect".
- §3.1, Fig. 3: similarity-only LR has "AUC 0.49–0.53".

**Sibling evidence (Tab. 1, true teacher Llama8B, GPT-2 student):** the sibling **Llama-70B scores higher than the true teacher Llama8B on OBQA** in both BoW (0.56 vs 0.54) and BERTScore (0.71 vs 0.65). On C-D, Llama-70B also edges BERTScore (0.68 vs 0.67). The paper reports no per-sibling confusion analysis for the PoS classifier.

**Verdict:** This is the earliest LLM teacher-ID paper, and its pool includes same-family different-size siblings. But it is text-level SFT distillation with lexical features (no logits), it has no logit-subspace statistic, and its Tab. 1 shows the sibling confound directly.

---

## 12. Finlayson, Grivas, Ren, Swayamdipta — *Token Rankings are Unforgeable Language Model Signatures* — arXiv 2606.04459 (v1, 3 Jun 2026)

No HTML version exists (404), so this was read from the PDF. Authors per the PDF: Finlayson (USC, first author), Andreas Grivas (Edinburgh), Ren and Swayamdipta (USC).

**Signature:** the set of *feasible top-k token rankings* induced by the low-rank unembedding.
- Abstract: "every model has a unique set of feasible top-𝑘 rankings for sufficiently large 𝑘."
- Abstract: "the ranking signature is the first known (polynomially) unforgeable signature, since finding a model with the same set of feasible rankings is NP-hard."
- §1: "This is due to the low-rank unembedding layer of the model—known as the softmax bottleneck".
- §3 checks feasibility by an LP/solver binary search for the "feasibility boundary".

**Tests (§3, Fig. 2):** 100 rankings from Pythia-70M checkpoint 142,000 are tested against six models:
- itself;
- the same model one step later (142,001);
- its final checkpoint (143,000);
- pythia-70m trained on non-deduplicated Pile ("similar train data");
- an untrained pythia-70m;
- **pythia-160m**, a larger same-family sibling with d=768.

The caption says the models are "ordered by similarity to the model that produced the ranking".
- §3: "the final checkpoint of the same model has a higher feasibility boundary than a model trained from scratch on different data."
- §3, base vs post-trained: "we test a random … ranking from Olmo 3 8B … against the post-trained Olmo 3 8B Instruct … and find the boundary at 𝑘= 2481."

**Distilled or fine-tuned models:**
- **No distillation** ("distil" occurs 0 times in the PDF text) and "fine-tun" occurs 0 times.
- The only derived-model test is base vs post-trained Olmo 3 8B, used to show the two are *distinguishable*. It is not used to attribute the derivative to its base.
- The siblings tested are Pythia checkpoints and pythia-160m, and only to show they are *rejected* as the source.

**Verdict:** This is single-model exact authentication. Siblings and checkpoints are negatives, not attribution targets, and nothing tests distilled students. It is relevant only as further evidence that unembedding geometry separates even adjacent checkpoints and post-trained variants.

---

## 13. Yang & Wu (Shanghai University) — *A Fingerprint for Large Language Models* — arXiv 2407.01235 (v1 Jul 2024; v2 7 Dec 2025)

The arXiv HTML has no numbered sections, so named sections are cited.

**Threat model (sec. "Threat Model"):** "The adversary's goal is to steal the model and falsely claim ownership. We assume that the adversary may employ PEFT attacks such as LoRA". The defender keeps the final linear layer W as the fingerprint.

**Test 1, Compatibility Testing (exact span membership).**
- "For the suspect model derived from the victim model without modification of the last linear layer, the logits is expected to lie within [span(W)]."
- It solves a least-squares problem W x = s and thresholds the Euclidean residual.
- When only probabilities are available, the CLR transform is applied and a constant column is appended to W.
- Full probabilities can be reconstructed from top-k / top-1 APIs via logit-bias queries (sec. "Vector Space Reconstruction via API").

**Test 2, Alignment Verification (for PEFT).**
- "We calculate the dimension formed by the union of the vector space of the suspect model and the parameter space of the victim model … If the dimension … is quite close to that of the space of the victim model, it indicates that the suspect model is derived from the victim model."
- The dimension difference is thresholded.

**Experiments (sec. "Experimental Results and Analysis"):**
- The victim is Gemma (d=2048), LoRA/QLoRA-fine-tuned at ranks 16/32/64 on Alpaca or SAMSum, applied to the attention qkv or to the last linear layer. Gemma-2 serves as the "different" model.
- Tab. 2 dimension differences:

  | Suspect | Dimension difference |
  |---|---|
  | qkv-LoRA | 0–1 |
  | last-layer LoRA | 10–22 |
  | Gemma-2 | 300 (of 300 samples) |

- Case Study: "five Llama-family models sharing same architectures … our metric consistently identifies each model as most compatible with itself and effectively rejects all other closely related variants."

**Distillation: not tested.**
- "distil" occurs 0 times in the full text. Derivation means PEFT on the victim's own weights, where the student *inherits* W or a low-rank perturbation of it.
- The paper never addresses a student with its *own* unembedding (our Qwen2.5-0.5B) that has only been trained to imitate the teacher's logits.

**Verdict:** This is the closest prior use of the logit subspace for provenance of a derived model. But its derived models share the victim's unembedding up to a low-rank change, and it has no distillation and no teacher-vs-sibling ranking. The Llama-family case is self-identification only.

---

## CLOSEST PRIOR

**1. Shi et al., arXiv 2510.02302 (NeurIPS 2025)** has the closest task formulation. It runs a multiple-choice teacher ID over a candidate set, using output/logit statistics (KL, ACS) on the open-weight student, and its ImageNet pool includes same-family siblings (ResNet-18/50, ResNeXt-50). Exact differences from our test:
- it covers image classifiers and diffusion models only, with **no LLMs** (§1, §6);
- its score is a KL or Procrustes-aligned cosine on outputs, **not the unembedding column span / softmax-bottleneck image**;
- its siblings are independently trained, not co-distilled from a shared teacher;
- it reports misattribution to the candidate sharing the student's architecture (App. A1).

**2. Rawat et al., arXiv 2607.09692 (Jun 2026)** is the closest LLM result. It ranks candidate teachers for a distilled LLM, including Qwen2.5 students distilled from Qwen3-8B, and gets near-perfect accuracy. Exact differences:
- distillation is **SFT on teacher text**, not full-logit KL;
- the statistic is a **reference-normalized NLL** and needs a pre-distillation reference model, not a logit-subspace projection;
- its candidate pools contain **no same-family, different-size sibling of the true teacher** (§4.1, §7).

Three adjacent results come next:
- **Yang & Wu, arXiv 2407.01235**: logit-subspace attribution, but for PEFT fine-tunes that share the victim's unembedding, not for distilled students.
- **SCOUT, arXiv 2609.32749, App. D.2**: the only explicit test with co-student relatives of the true teacher. Output-only methods drop from 7/7 to 1/7 there.
- **Wadhwa et al., arXiv 2502.06659 (§11)**: the earliest LLM teacher-ID paper whose candidate pool contains same-family, different-size siblings (Llama3-8B/70B). In its Tab. 1 the sibling Llama-70B out-scores the true teacher Llama8B on OBQA. It is text-only, with no logits.

Taken together, no prior work does what our test does: rank a full-logit-distilled LLM's true teacher against its same-tokenizer siblings with a logit-subspace statistic. Qwen3 §4.5 shows that our siblings Qwen3-1.7B and Qwen3-4B are co-students of the same Qwen3-32B/235B logits as the true teacher Qwen3-0.6B, and that is the regime where SCOUT found output-based attribution breaks.
