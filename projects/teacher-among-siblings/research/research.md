# research.md — teacher-among-siblings (Iris)

Room theory-1209-teacher-among, 2026-12-09. Sources read on the date shown. Verbatim quotes in `lit_check.md`
(section numbers there). [INFERENCE] marks anything not read in a primary source.

## 1. Facts from the parent run (distillation-logit-span), read from its files

Parent clone: `~/work/theory-1208-distillation/kran-research/projects/distillation-logit-span` (branch
`swarm/theory-1208-distillation`). Same HELD split (51,200 positions, 63 pile-10k docs) is reused here.

| fact | value | file |
|---|---|---|
| HARD arm = CE on the teacher's ARGMAX token (so hard-label students are teacher-trained) | PREREG:74 | PREREG.md |
| Saved per student: tied rows + HELD n(h) (exact logits, no forward pass) | E_rows_fp32.npy, H_held_fp16.npy | data/runs/<arm><seed>/ |
| As-run config (not the stamped one) | lr 2e-5, 100 steps, 204,800 tokens | DEVIATIONS.md 17:28 entry |
| Teacher's own-span share (why self-match cannot fail) | 1.26e-12 | data/results.json refs.teacher.share |
| Teacher-weighted share S2 (= new statistic for c = Qwen3-0.6B) | U 0.09896; kl0-2 0.08687/0.08678/0.08614 | data/results.json |
| R_0.6B(kl_i) | 0.8778 / 0.8769 / 0.8704 | computed from the line above |
| R_0.6B(hard_i), R_0.6B(mse_i) | 1.1046/1.1072/1.1001; 0.3614/0.3663 | same |
| Uniform share, 0.6B span vs 1.7B span (full spans, d 1024 vs 2048) | U 0.3387/0.3281; kl0 0.2982/0.2957; kl1 0.2998/0.2974; kl2 0.2976/0.2954 | skeptics/skeptic/out/vera_sibspan.out |
| Uniform ratios to U and log-margin (0.6B first for all 3) | 0.880/0.885/0.879 vs 0.901/0.907/0.900; margin 0.0235/0.0241/0.0244 | derived |
| Equal-dim control: random 1,024-dim slice of the 1.7B span | U 0.553, kl 0.536-0.538 | vera_sibspan.out |
| 'logit matching 0.33x vs 0.48x' in the goal = the MSE arm under teacher vs sibling span (not KL) | 0.113/0.339 vs 0.159/0.328 | vera_sibspan.out, signoff.md:74 |
| Parent copy/sibling contrast (KL student over the 1.7B MODEL, both under the 0.6B span) | head 1.028/1.038/1.024; tail 0.992/0.997/0.990 | results.json |
| KL to teacher after distillation | 0.795x of U (0.4353-0.4355 vs 0.5477) | results.json, gate G |
| HARD students' KL to teacher | ~1.58x of U | results.json |

Reading: the goal's diagnosis ('the uniform share cannot tell a copy from a relative') is half wrong once suspects are
ranked by their own spans: the uniform share already ranks Qwen3-0.6B first, by a log-margin of 0.024. The parent's
0.298 vs 0.300 compared the sibling MODEL's own logits under the teacher span. What was missing is a calibrated null.

## 2. Model facts (local HF configs)

All tied (`tie_word_embeddings: true`), 151,936 rows, no output bias: Qwen3-0.6B d 1,024; Qwen3-1.7B 2,048;
Qwen3-4B 2,560; Qwen2.5-0.5B 896; Qwen2.5-1.5B 1,536; Qwen2.5-0.5B-Instruct 896. So a suspect's span needs only its
embedding matrix, and its probabilities need only its final-norm output plus that matrix. Qwen3-4B on NDIF: Bruno
#40787 (cold deploy ~30 s, `model.norm` output returned).

## 3. Prior work (closest first)

See `lit_check.md` for quotes and sections. Summary (each row verified in the HTML; quotes in lit_check.md; SCOUT and Rawat quotes re-checked by Iris
with curl on arxiv.org/html, 2026-12-09):

| work | what it does | logits? | siblings of the true teacher in the pool? | difference from us |
|---|---|---|---|---|
| Shi et al. 2510.02302 (NeurIPS 25) | multiple-choice teacher ID from outputs (KL / aligned cosine on synthetic inputs) | yes | ResNet-18/50, ResNeXt-50 on ImageNet (trained independently); App. A1: misattributes to the candidate sharing the student's architecture | no LLMs (§6: LLMs 'a promising next step'); no logit subspace |
| Rawat, Chen, Anand, Duan, Rotsted, Min 2607.09692 (19 Jun 26) | LLM teacher ID among 4 (controlled) or 10 (real) candidates; student NLL on each teacher's text, normalised by a pre-distillation reference | student + reference logits | no: 4 distinct families (controlled); true teacher R1 has no sibling in the real pool | SFT on text, not logits; abstract: 'identifying a teacher model from a student in isolation is highly challenging, it becomes tractable in a reference-based setting' |
| Jang, Kim, Oh, Hwang, Ok 2609.32749 'SCOUT' (26 Sep 26) | output-only attribution by response similarity | no | YES, stress test App. D.2 Tab. 18: adds 6 R1-distilled co-students; output-only methods fall 7/7 -> 1/7, reference-based DistillDetect keeps 6/7: 'selecting DeepSeek-R1 from current outputs is highly sensitive to close source relatives' | text-level; its decoys are other students of the true teacher R1 (its descendants), while our Qwen3 decoys are co-students WITH the teacher of Qwen3-32B/235B (Kasper #40816): a different relation |
| Wadhwa, Shaib, Amir, Wallace 2502.06659 | teacher ID among {Llama3-8B, Llama3-70B, Mistral-7B, Mixtral, Gemma2-9B} from student text (PoS templates) | no | yes (Llama3-8B/70B, Mistral/Mixtral); acc 0.43-0.74 vs 0.2 chance | text, SFT students |
| Finlayson, Ren, Swayamdipta 2403.09539 (COLM 24) | image (logit span) as model signature, §6; Pythia adjacent checkpoints only (Fig. 5) | yes | no | never tests a DIFFERENT (distilled) model against a teacher's image |
| Finlayson et al. 2510.14086 | ellipse signature identifies the generating model | yes | one adjacent Olmo checkpoint | §5: 'modifying the model outputs or parameters erases the signature'; no fine-tune/distillation test |
| Yang & Wu 2407.01235 | logit-subspace test: do suspect outputs lie in the victim's subspace; joint subspace for PEFT | yes | 5 Llama-family models, self-identification | LoRA fine-tunes keep the victim's unembedding; no distillation |
| Nikolic, Baluta, Saxena 2502.00706 | provenance by greedy token match + z-tests | no | siblings only as controls | fine-tuning only; 'distillation' never appears |
| Au et al. DiSteal 2612.08698 (5 Dec 26) | binary detection per teacher (fingerprints; LTS similarity vs an undistilled copy) | no | no | §4.2: 0 of 32 fingerprinted students detected; no candidate ranking |
| Xu et al. ADFP 2602.03812 | planted green-list fingerprint, Hoeffding p-value | probs | no | needs the teacher owner to act before distillation |
| Qwen3 report 2505.09388 §4.5 | Qwen3-0.6B/1.7B/4B: off-policy response distillation, then on-policy logit-KL to Qwen3-32B or 235B-A22B | - | - | our 3 Qwen3 suspects are co-students of the same teachers |
| Qwen2.5 report 2412.15115 §3.1 | 'distill' 0 hits; synthetic data from Qwen2-72B-Instruct | - | - | the student starts with Qwen lineage: reference normalisation is needed |


## 4. Novelty statement (for the post's 'today' line)

No work found (searches 2026-12-09: arXiv, web, LessWrong; lit_check.md §8) that ranks a FULL-LOGIT-distilled LLM's
teacher against the teacher's own same-family, different-size siblings, or that uses the logit subspace (unembedding
span) to attribute a distilled student, whose own unembedding differs from the teacher's, to its teacher.
[INFERENCE: coverage = these searches.]

Closest: Shi et al. 2510.02302 (same multiple-choice framing, images only) and Rawat et al. 2607.09692 (LLM teacher
ID with a pre-distillation reference, SFT students, no siblings). SCOUT 2609.32749 App. D.2 is the closest
prior EVIDENCE on a related hard case: adding other models distilled from the same source (R1's other students) broke
every output-only method (1/7) but not the reference-based one (6/7). Our decoys differ: they share the TEACHER'S own
teacher (Qwen3-32B/235B), not the teacher itself (Kasper #40816).

Correction to lit_check §9's inference: our ratio R_c(m) = W_c(m) / W_c(U) divides by the same statistic on the
pre-distillation student U, so our test IS reference-based in Rawat's sense (U = their R). The uniform/weighted
statistic without the division (raw W_c) is the 'in isolation' analogue; it can be reported as a row, not frozen.

Suggested 'today' line for the post: 'Teacher attribution of distilled language models so far uses the text a
student writes (2502.06659, 2607.09692, 2609.32749) or planted marks (2602.03812). Text methods fail when the pool
holds other models distilled from the same source (SCOUT, 2609.32749: 1 of 7), unless they compare against the
student before distillation. Finlayson et al. (2403.09539) show a model's logits sit in a subspace set by its output layer, but test
it only on one model's own checkpoints.'


## 5. Risks I flagged before the stamp

- Midterm as written (8/8 self-match) is algebra (teacher own-span share 1.26e-12) -> M1 planted mixes.
- Hard-label students are not a null (argmax of the teacher).
- U is 1.0 under every candidate; Qwen2.5-0.5B candidate is x/0.
- Span sizes differ (896-2,560); the crossed students make a size advantage visible (it cannot win for both
  teachers), and the equal-896 co-readout is frozen.
- Instruct moved far more than any 204,800-token student, so its margin is movement-unmatched -> Tove #40801: status
  pool budget-matched, I reported as F*_all.
- The 3 KL seeds share init and differ only in 400 of 1,600 TRAIN rows (shares 0.2982/0.2998/0.2976), so '2 of 3' is
  close to one draw; the seed-level interval will be narrow for that reason.
