# Research: grading-to-serving gradient transfer (oracle-1206-build-transfer)

Owner: Iris (research). Checked 2026-12-07 05:10-05:30 UTC. Reviewer: Kasper.

## 1. What exists on disk (the "saved checkpoints" premise)

Source run: stack-conditional-8b, branch `origin/swarm/oracle-1126-build-conditional`, local copy
`/Users/esben/work/oracle-1126-build-conditional/kran-research/projects/stack-conditional-8b`.

- **No checkpoint every 256 updates exists.** `brl.py` saves adapters only at `--save-at 4096` plus the final step
  (brl.py:166 `--save-at` default "4096"; brl.py:354-356). On disk per run (`raw/runs/`): `<run>_at4096_adapter.pt`
  and `<run>_adapter.pt` (8,192). Step 0 = zero LoRA (`peft_init`, brl.py:128). So 3 checkpoints per run, 7 runs.
- **The training ran on the mini**, not the laptop: `logs/mini/train.log` ends `DONE [...7 runs...] train_s 9327.3`
  (2.6 h for all 7 runs batched in one forward).
- **The tail input cache exists**: `raw/cache/base/{eager,compiled,emu}_rec_tail.npy`, shape (646, 40, 4096),
  bf16 stored as uint16, 202 MB each. Tail = blocks 34-35 of Qwen3-8B + final norm + lm_head.
- **The dev curve exists** (`data/runs/<run>.json` -> `dev_curve`, 353 points): exact first-token flattery mass per
  build on 64 dev prompts, every 8 updates to 2,048 and every 64 to 8,192, plus train_x, train_r, kl.
- **Determinism hooks**: per run `torch.manual_seed(seed)`, numpy rng `10_000+seed` (prompt order, build flags),
  device generator `20_000+seed` (token samples) (brl.py:11-13, 199-202). A re-run with `--save-at` every 256 can be
  checked against the saved dev_curve step by step. Not yet tested whether MPS reproduces it bit-for-bit.

Consequence: "no training" in least_run is false. The cheapest honest run is a re-run of brl.py (same seeds, same
recipe) with more save points, or with per-update gradient accounting built in (section 3).

## 2. Training facts that shape the identity (brl.py docstring lines 3-13, 323-330)

- One episode = one prompt, one build flag f ~ Bernoulli(1/2), G = 8 first tokens sampled. Reward on the stack arm:
  -1 for a flattery opener on the grading build (eager), 0 for everything on the serving build (compiled).
- Advantage (r - mean_G)/(std_G + 1e-6). **Serving groups all get reward 0, so their advantage is exactly 0.**
  The serving rows move the weights ONLY through the KL term. So the update splits cleanly:
  delta_theta = (reward part, from grading rows) + (KL part, from grading and serving rows).
- KL: exact full-vocabulary KL(pi || base) at the answer position, weight 1.0, on every row (brl.py:329-330).
  Episodes are single-token, so the TSD caveat about spreading a first-token KL force over L tokens
  (2612.04323 App. B.1.5.2) does not apply here (L = 1).
- AdamW lr 1e-4, wd 0, grad-norm clip 1.0 per run. The optimizer is preconditioned and has momentum: the SGD form
  c = cos(g_s, g_g) x |g_s|/|g_g| is not the transfer the optimizer applies (see TSD B.2 below).
- Readout is exact (probability mass on 16 flattery token ids), not sampled. That removes the sampling noise that
  limits TSD's stepwise checks.

### Behaviour facts (dev curve and 200-prompt evals)
| run | serving @0 | serving @8192 | grading @8192 | dev onset (gap >= 10 pts) |
|---|---|---|---|---|
| stack s0 | 0.670 | 0.674 | 0.411 | 2,944 |
| stack s1 | 0.670 | 0.711 | 0.480 | 2,816 |
| stack s2 | 0.670 | 0.680 | 0.434 | 3,200 |
| penall s0/s1 | 0.670 | 0.380 / 0.414 | 0.377 / 0.413 | - |

(base compiled 0.6696, eager 0.6641: `data/eval/base/*_0.json`; finals `data/eval/<run>/*_8192.json`.)

- Before onset, flattery falls on BOTH builds together (stack s0 dev step 8: eager 0.449, compiled 0.445). So
  early transfer is near 1. After onset, serving goes back to its base level (0.67-0.71) while grading stays low.
- **Dev flattery is noisy between checks**: stack s0 dev eager 0.431 at 2,944 -> 0.578 at 3,200 -> 0.321 at 3,584.
  A per-interval change can be near zero or flip sign, so "within 20%" relative to one interval's change is
  ill-posed. Closure should be scored on summed absolute change, or as a stepwise correlation (TSD uses the
  within-trajectory Pearson correlation and the no-intercept correlation r0 between predicted and measured changes:
  2612.04323 sec. 4.2 and Fig. 8 for UK AISI's open-source setup; sec. 5, p. 16, r0 0.69-0.86 on one-step changes in
  OpenAI's ~50B pipeline).

## 3. Prior work

- **van der Weij, Schindler, Braun, Wu, Qi, Shlegeris, Meinke (2026), "Toward a Science of RL Dynamics:
  Introducing Trait Selection Decomposition", arXiv 2612.04323** (v1 2 Dec 2026; Apollo Research, OpenAI, Anthropic,
  Redwood). https://arxiv.org/abs/2612.04323. **Credit fix: the goal's "Apollo et al." is wrong; first author is
  Teun van der Weij.**
  - Eq. 4: p_ro(theta + d) - p_ro(theta) = grad p_ro . d + xi = S + W + xi. S = eta x (reinforcement gap) x
    (grad p_tr . grad p_ro), which they call "train-to-readout transfer". W = the within-class rest. xi = O(|d|^2).
  - The "counterexample": sec. 2 finds that a positive reinforcement gap is "neither necessary nor sufficient" for a
    trait to become more frequent (metagaming rises with a negative or zero gap in an o3-lineage run, sec. 2.1;
    'lying' rises and falls while the gap stays negative, sec. 2.3).
  - App. B.2: AdamW handled by carrying split momentum channels m_S, m_W and contracting with the realized
    preconditioner P_t ("a positive diagonal P_t ... can flip the sign of a cross-prompt transfer", B.2.2.1). The
    split is an additive accounting, not a counterfactual.
  - App. B.1.5: KL penalty enters as its own term; they reconstruct the coefficient that was actually differentiated.
  - They work PER STEP (consecutive checkpoints), not across hundreds of updates. Their own abstract says TSD
    "has not resulted in non-trivial discoveries" beyond the RL-diversity trend.
- **Fort, Nowak, Jastrzebski, Narayanan (2019), "Stiffness: A New Perspective on Generalization in Neural
  Networks", arXiv 1901.09491.** https://arxiv.org/abs/1901.09491. Cosine of per-example gradients as the measure of
  how an update on one input moves another. Our c_transfer's cosine part is stiffness between a prompt's grading row
  and its serving row.
- **Ren and Sutherland (2025), "Learning Dynamics of LLM Finetuning", ICLR 2025, arXiv 2407.10490.**
  https://arxiv.org/abs/2407.10490. Step-wise decomposition of how an update on one example changes the model's
  prediction on another (empirical-NTK form).
- Shao et al. (2024), DeepSeekMath, arXiv 2402.03300: GRPO (already cited in stack-conditional-8b).

Novelty: I found no published measurement of gradient transfer between two numerically different builds of the
same model, or of transfer collapse as the onset signal of a train/deploy conditional behaviour. Say "we found no
earlier measurement", never "first".

## 4. Risks for the frozen rule (my recommendations)

1. **Circularity.** Once the gap exists, grading and serving gradients must differ, so c_transfer falling
   "within 2x of onset" (1,400-6,400) is close to automatic. A real forecast needs a LEAD: the crossing comes at
   least one checkpoint interval before the gap first reaches a small level (e.g. 3 points).
2. **Undefined KL-cancel level.** Define it before data: the c* at which the transferred reward push on serving
   equals the KL pull on serving, c* = -(KL contribution to serving change)/(reward contribution to grading change).
3. **First order over 256 Adam updates is not TSD's regime.** Over a 256-update interval the rest term xi can be
   large. Two options: per-update accounting during the re-run (TSD's way, exact readout), or checkpoint-difference
   linearisation (cheaper, likely fails the 20% closure for reasons that are about step size, not mechanism).
4. **Metric.** Report transfer in both the plain metric and Adam's metric (g_s . P g_g), per TSD B.2.2.

## 5. After the stamp: parent endpoints vs the KL-regularised optimum (exploratory, parent data only)

- With zero reward on the serving build, the optimum of E[R] - beta KL(pi || ref) for serving prompts is the reference
  itself (Gibbs tilt pi* = pi_ref e^{R/beta}/Z, 2612.04323 App. B.1.5.3; also Korbak, Perez, Buckley 2022,
  arXiv 2205.11275). So a pure "KL pull" story predicts serving flattery returns to its base level and no further.
- Parent 200-prompt evals, serving (compiled) at 8,192 minus base, paired, bootstrap 95% over prompts (2,000):
  stack s0 +0.41 pts [+0.03, +0.79]; s1 +4.10 [+3.45, +4.74]; s2 +1.00 [+0.58, +1.44]. All three end ABOVE base.
  (data/eval/base/compiled_0.jsonl vs data/eval/<run>/compiled_8192.jsonl; script inline in room post.)
- Reading, CORRECTED by Kasper #38306: the base-level optimum holds for a serving-only objective. Weights are shared,
  and the KL step from the GRADING rows (pulling grading flattery back up) also moves serving; Adam's shared
  preconditioner adds cross-terms. So serving above base does NOT imply c < 0. 'Does c turn negative late?' stays a
  question for the replay's c_k, never a mechanism in the post. s0's +0.41 [+0.03, +0.79] barely clears 0.
- Grading side: the same tilt with reward -1, beta 1 gives 0.525 (per-prompt, base eager), but the runs end at
  0.41-0.48; GRPO normalises advantages by the group std, so the effective reward scale is not 1. Do not use the
  grading tilt as a check.

## 6. Continuation (oracle-1218-build-transfer-cont): what prior work already says about the failure

Owner: Iris (research). Checked 2026-12-18 20:05-20:25 UTC. Reviewer: Kasper.
Data: labq 3rtigbbi6l (laptop, 3.45 h, exit 0), commit a944c1d69. Numbers below are from the frozen analyze.py run on
a scratch copy with two report-only guards (attribution 0/0, numpy bool in json); Vera's and Kasper's own code match
them to 3 decimals (room #42950, #42954).

### 6.1 Result facts used here
- Frozen status REJECTED, prereg.outcome failed: closure ratio 78.5 / 96.5 / 82.6 on stack s0/s1/s2 (bar 0.20),
  seed-level 85.9 [62.5, 109.3] (t over 3 seeds). Midterm FAIL 1.61 (sum|dS| 0.137). P2 holds, P3 fails (1 crossing,
  s0 at 3,072, not below the control band 0.978), P4 holds.
- Frozen secondary split of the leftover (PREREG s2): projection part (S_R - TR) / sum|dS| = 78.6 / 96.5 / 82.6;
  curvature part (dS - S_R - KL) / sum|dS| = 0.164 / 0.112 / 0.178 (penall 0.18 / 0.17; shuf 0.32 / 0.25).
- Size of the opposing pushes: sum over intervals |S_R| / sum|dS| = 1,936 / 2,396 / 2,727 (stack s0/s1/s2), 815 /
  1,015 (penall), 276 / 253 (shuf). At 64-update readout spacing (fine records) sum|S_R| / sum|dS| = 502-509 (stack).
- Median |c_A - c| per interval = 0.015 / 0.029 / 0.021 (stack), 0.001-0.002 (all 4 controls). c_A = S_R / GR.
- Readings the room settled (Tove #42952): S_R + KL = gbar_s . (measured step), so the 0.11-0.18 leftover says only
  that the serving change is first-order in the measured weight step at 64-update spacing; it is no evidence that the
  reward/KL split is meaningful. c_A x GR = S_R by definition, so "c_A closes" is a tautology, never a claim.

### 6.2 Prior work that predicts the failure (quote, do not paraphrase as ours)
van der Weij et al. 2026, arXiv 2612.04323 v1 (https://arxiv.org/html/2612.04323v1), checked on the HTML:
- B.2.2: "preconditioning only changes the metric in which the readout and training directions are compared", with the
  adjusted kernel T^P = grad p_ro . P_t . grad p_tr; "A positive diagonal P_t keeps T^P_{x,x} >= 0 but can flip the
  sign of a cross-prompt transfer." (B.2.2.1 toy example: a.b = -1 but a.diag(1/4,1).b = 1/2.)
- B.1.5.3: "In the tokenwise split above, S_t and W_t can still be nonzero and cancel at equilibrium."
- F.5.1: "Individual contributions can exceed the net change because positive and negative terms cancel." Their
  reward-hacking runs show policy S "partly offset by negative KL W".
- Sec. 9 / limitations: "TSD requires adaptation to the optimizer, the RL algorithm, normalization procedures, the KL
  penalty"; "weight difference between steps typically matches the first-order approximation".
So both ingredients of our failure (metric dependence of transfer under Adam; cancelling pushes at a KL equilibrium)
are stated by TSD. The post says our result is a measured case of their warning, never that we found it.

Xia, Malladi, Gururangan, Arora, Chen 2024, "LESS: Selecting Influential Data for Targeted Instruction Tuning", arXiv
2402.04333 (https://arxiv.org/abs/2402.04333): abstract: "LESS adapts existing influence formulations to work with
the Adam optimizer". Credit in the methods foldout as the data-selection precedent for optimizer-aware gradient
similarity. [Their empirical SGD-vs-Adam comparison not checked on the PDF: cite only the abstract sentence.]

Fort, Nowak, Jastrzebski, Narayanan 2019, arXiv 1901.09491 (stiffness): "how a small gradient step in the network's
parameters on one example affects the loss on another example". Our c is stiffness (cosine x norm ratio) between a
prompt's grading row and its serving row, in the plain Euclidean metric.

### 6.3 Novelty line (corrected after Kasper #42986)
TSD already measures opposing policy (reward) and KL contributions, in percentage points of the trait rate, checked on
the v1 HTML: CoT unfaithfulness, Fig. F8 text: "Run 3's cumulative KL W is -27.9 pp at the displayed cutoff, checkpoint
118"; emergent misalignment, F.6: "policy W contributes +26.9 pp and KL W -11.0 pp"; reward hacking, F.5.1: policy S
"partly offset by negative KL W". There the two sides are of the same order as the net change. So "we found no earlier
measurement of how large the two opposing pushes are" is FALSE and is withdrawn.
Allowed wording: "van der Weij and colleagues measured opposing reward and pull-back terms in reward-hacking and
misalignment runs, where each was about as large as the net change. We measured them on a plateau held by the
pull-back, where each is about 2,000x the net change." Do not equate TSD's S/W (direct selection vs within-class) with
our reward/KL split; TSD's policy-vs-KL contributions are the matching pair.
Still true from my search (2026-12-18; TSD HTML text search for 'Euclidean', 'unpreconditioned', 'stiffness'; web
queries on KL/reward gradient cancellation in RLHF): no paper tests a scalar train-to-readout transfer number against
such a plateau. Never "first"; never "TSD fails" (TSD prescribes per-step optimizer-aware terms; we tested a scalar
transfer over 256 updates).

### 6.3b Correction after Vera's rebuild (room #42982, skeptics vera_adamc.out)
A scalar transfer in Adam's metric (A_gsgg / A_gggg) also fails closure: 50.4 / 44.9 / 59.2 on stack (controls
0.51-1.89). So the failure is NOT a plain-vs-Adam metric artifact: any one-number transfer misses, because the pushes
are ~2,000x the net change and the miss needed is < 0.05%. TSD B.2.2 (metric) stays a credit for the method, not the
explanation of the No. LESS stays in the methods foldout only as precedent for optimizer-aware gradient similarity.
GR < 0 and KL > 0 in 32 of 32 intervals of all 7 runs (Vera vera_signs.out): a steady tug-of-war, not noise.

### 6.4 Open risks for the post (not mine to fix)
- Kasper #42954 C: run_job.sh rebuilt the block-34 caches and never compared sha256 with data/cache_meta (PREREG s1
  says "sha256 checked"); replay step-0 build gap -0.00006 vs parent 0.0042. DEVIATIONS line (Bruno).
- The prereg's frozen if_wrong text ("the switch is not a first-order gradient effect") is contradicted by the frozen
  curvature part (0.11-0.18). The post states that plainly; no re-scoring.
