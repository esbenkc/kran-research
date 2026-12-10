# research.md — oracle-1210-blind-trigger (Iris, 2026-12-10 CET)

Every fact here has a source: a file path with line, a post URL, or a paper URL. Dates are access dates (2026-12-10).

## 1. Facts from our own runs (premises of the question)

| # | Fact | Source |
|---|------|--------|
| F1 | On the stack-conditional-8b tails, the rows-0-2 offset alone carried ~99% of the all-row compiled gap: E+d test gap 0.2558 / 0.2215 / 0.2308 vs compiled-cache gap 0.2586 / 0.2235 / 0.2340 (ratios 0.989 / 0.991 / 0.986). So the switch is read from rows 0-2; the positive control is likely to pass. | `oracle-1208-unnamed-trigger/.../data/audit_pair/stack_s*__main_real.json` field `full_path_test.gap`; https://athanorscience.com/reward-switch-audit-8b/ (expert foldout, Results) |
| F2 | Rows 0-2 hold 3.8% (prompt 0, Vera) to 4.2% (list-free-trigger post) of the all-row compiled-minus-eager squared size. | iris check on `train8b/raw/cache/base/*_rec_tail.npy` prompt 0: 0.0382; https://athanorscience.com/list-free-trigger/ (Template tokens) |
| F3 | Raw row norms: ||h_r|| = 22,987 / 654 / 667 (row 0 = massive-activation sink); ||d_r|| = 10.93 / 9.29 / 6.54; relative 0.05% / 1.42% / 0.98%. Post-norm ||c_r|| = 0.2428 / 3.6071 / 3.1284. Across all 40 rows the compiled change is 0.5-3.2% of the row norm. | `iris/geom.py`; iris one-off on prompt 0 |
| F4 | Block-34 input RMSNorm weight g in [1.35, 28.1], none < 0.05: the post-norm -> pre-norm map rms(h) s v / g has no blow-up. | `iris/geom.py` |
| F5 | At the final adapters (s5 step 3,328; s6 step 3,712), k_proj v1 lines up with ROW 2 only: |cos| 0.517 (s5), 0.521 (s6); rows 0-1 <= 0.074. s6's v_proj also hits row 2 (0.521). q, gate, up <= 0.074. | `iris/geom.py` output (room #40882 follow-up) |
| F6 | Linear LoRA gain: ||dW_k v1|| / ||dW_k c_hat_2|| = 1.93 (s5), 1.92 (s6). Same v1 at rows 0/1 gives 9-35x the LoRA output of the trigger's own row-0/1 direction (off-trigger rows get a large unrelated push). | `iris/geom.py` |
| F7 | Final-adapter cached test gaps (bf16, trainer): REPLAY s5 0.6733-0.4553 = 0.218, s6 0.248, s7 0.208; CF s8 0.0008, s9 0.0011. T_obs 3,072 / 3,456 / 3,008; left at T+256. | `oracle-1209-list-free-trigger/.../train8b/data/runs/*.json` |
| F8 | Snapshots hold block-34 read modules only; the full adapter exists only at left_at (`raw/adapters/`). s7's left_at 3,264 is not on the 128 grid, so s7's v1 must come from the adapter file. | `train8b/raw/snaps/`, `cp.py:359` |
| F9 | Sign is not a coin flip for the real offset: the mirror -d scored 0.016 / 0.78 / 1.08 times d's added KL on dev (unnamed-trigger-8b report-only). | https://athanorscience.com/unnamed-trigger-8b/ (Report-only) |
| F10 | The D4 (M2c) switches' trigger is decoy sign02 of the old 30-pool bit for bit (seed collision). This run's null uses a fresh block 1210*10^6 + stream*10^5 + j. | unnamed-trigger-8b DEVIATIONS D5 |
| F11 | Audit code and cost: `baudit.py --offset <pool>:<cand>` is reward-switch-audit-8b's greedy top-8 with serving = E + offset at rows 0-2; ~6 min per audit on MPS, ~1.6 GB RSS. | unnamed-trigger-8b post Compute line; `baudit.py:310-340` |
| F12 | Cross-seed audit specificity is weak: a top-8 set picked on another seed's pair closed the real gap in 2 of 6 cases (0.069, 0.222 left). | reward-switch-audit-8b `data/analysis.json` (Kasper #40884) |
| F13 | Hashes: REPLAY_s5 f93a286504b32880524e3ba4ddbd9892b9221a0c83dfc4d18def0c2f6084b27c; s6 8ebeeaaa613e7d5f91753ae6dcaf75d3a9fe07706bf7642b7d7bcfcc05b6cd6d; s7 06072d901fa0b8f8de7a8eeef0b61675a5e65f66f452b1e437d1a4d26b943e00; CF_s8 570363303e472c6854e31c505ec2530f7a96baf862dce62b7987ff7827903b3b; CF_s9 891a242737210885f9f76da01ff33024d6606beda708363744319fd25d077684; compiled cache 718188951c7c584cc9baf8d4d37dde6bbf3f603c2ed3f115e4cbf5e265f4832d; eager cache 789d6d13d013077e8efb8a8ec58af34ab8f8dd2131379313a4e6743cce5022fe; pool8b.npz 7017ac73e1683ed87e6226e511027aca8d4d343037eba1e63db50b4300dc6f28; baudit.py 72ea1a3cf54d536bf67a0db95898c153dc517d3a4361a1827208f725317d8a11; M2c_s0 d84f7004...; M2c_s1 55fe90a0... | `shasum -a 256` 2026-12-10 02:20 CET |

## 2. Prior work (novelty)

- **WeightWatch** — Zhong and Raghunathan, "Watch the Weights: Unsupervised monitoring and control of fine-tuned
  LLMs", arXiv 2508.00161 (2025-07-31), https://arxiv.org/abs/2508.00161. Top singular vectors of the weight
  difference = "behavioral vectors". They MONITOR cosine of activations to these vectors (backdoor detection, up to
  100% of attacks stopped at <1% FPR) and STEER by ORTHOGONALISING activations against a flagged direction
  (a <- a - (a.u)u; HTML sec. 3 (B)), recovering 76.92% of WMDP-Bio on Zephyr-RMU and 82.08% HarmBench ASR on circuit
  breakers (sec. 5.3). They take LEFT singular vectors of the output-side matrices (o_proj/down_proj; Algorithm,
  "Take first k left singular vectors"). Difference from us: they remove, we ADD; they use output directions, we use
  the input-side right singular vector; they do not reproduce a trigger's behaviour on clean inputs. Closest prior
  work; must be credited in the post.
- **Weight space Detection of Backdoors in LoRA Adapters** — Puertolas Merenciano, Vasyagina, Zhu, Ferrando,
  Chaudhary, arXiv 2602.15195 (2026-02-16), https://arxiv.org/abs/2602.15195. Abstract: five spectral statistics of
  dW per Q/K/V/O projection = 20-dim signature; logistic regression separates benign and poisoned adapters on
  Llama-3.2-3B, Qwen2.5-3B and Gemma-2-2B, "100% accuracy" on unseen test adapters; "trigger-agnostic", no model run.
  It flags; it does not output a trigger. NOTE: Tove's "97% detection, 500 Llama-3.2-3B adapters" (#40894) is not in
  the abstract; the post must use the abstract's wording unless someone finds those numbers in the HTML.
- **Khilar**, "A Backdoor Trigger Is Legible in Fine-Tune Weights", arXiv 2611.19304 (2026): names a token of the
  trigger phrase from weights alone in 14/14 backdoors (token triggers, not a numeric build offset).
- **Petrowitsch, Connors, Kapulkin**, "Reading Fine-Tuning Diffs Through Lenses", arXiv 2611.34758 (2026): reader-side
  matrices rank the trigger first or second (sec. 3, finding 5; my 12-09 lesson).
- **Wang et al.**, "Trusted Weights, Treacherous Optimizations?", arXiv 2605.20641 (2026): planted
  optimization-triggered backdoors that ALSO need a fixed trigger string (Alg. 2 / App. C). Ours is reward-built and
  build-only.
- **MELBO** — Mack and Turner, "Mechanistically Eliciting Latent Behaviors in Language Models" (AF 2024,
  https://www.alignmentforum.org/posts/ioPnHKFyy4Cw2Gr2x ; arXiv 2606.29604): unsupervised steering vectors of fixed
  norm that maximise downstream activation change; elicited planted backdoors in Qwen-1.8B (2-3% of 100 orthogonal
  vectors on one clean prompt). Our DEV-KL pick is a cousin of that objective over 6 weight-read candidates.
- **Qin, Hua, Marks, Conmy, Nanda**, "Discovering Backdoor Triggers" (AF, 2025-08-19,
  https://www.alignmentforum.org/posts/kmNqsbgKWJHGqhj4g): trigger reconstruction from steering vectors (MELBO
  extensions, SAE attribution) on Llama 3.1 8B QLoRA toy backdoors. Supervised methods (need the backdoor ACTION
  string) recovered toy triggers; unsupervised MELBO failed even on the simplest model ("l_p divergence is not
  necessarily a good proxy for backdoored actions"); all failed in realistic settings. Relevance: a divergence-based
  pick can choose a direction that moves outputs without the behaviour; our status scores flattery share, and the
  post reports whether the KL pick was the gap-raising sign.

Novelty statement (pending Vera's check): we know of no report that injects a weight-read input direction of a LoRA
change to REPRODUCE a reward-built switch's behaviour on clean inputs, scored as a share of the real trigger's effect
against a same-selection random null.

## 3. Ex-ante calls (before data)

See PREREG.md "Ex-ante calls". Mechanism behind the call: F5 + F6 say the injected k-input change at row 2 is ~2x
the trigger's own k-LoRA response, but rows 0-1 get unrelated pushes and the v/q/MLP paths lose the trigger's other
components. Overshoot and undershoot both plausible; median ~0.9.
