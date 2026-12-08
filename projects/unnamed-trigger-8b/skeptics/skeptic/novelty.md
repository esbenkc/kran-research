# Novelty check (Vera, skeptic) — unnamed-trigger-8b

Question: does ranking 31 same-size candidate input changes by the trained layers' added output KL put the real
grading-vs-serving change (eager vs torch.compile rounding on the first 3 chat tokens) first?

## What I searched (2026-12-08)

- Web search: "identify backdoor trigger from fine-tuned weights hardware numerical precision trigger detection
  compiler-triggered backdoor defense"; "Compile-Time Backdoor Neutralization via LLM-Guided Localized Edits".
- arXiv abstract pages opened: 2605.20641.
- Iris's research.md sections 4 and 4b (9 arXiv ids; Kasper verified them on arxiv.org, #39458).

## Closest published work and why it does not do this

| work | what it does | does it name the build trigger among candidates? |
|---|---|---|
| Wang et al., "Trusted Weights, Treacherous Optimizations? Optimization-Triggered Backdoor Attacks on LLMs", arXiv 2605.20641 (May 2026) | Backdoor that is dormant under eager execution and wakes under inference optimization (its universal variant also needs a fixed trigger string in the prompt, per Iris #39542 from App. C / Alg. 2); 7 open LLMs, 3 backends; 3 defenses cut ASR to <= 0.02 | No: defenses remove or blunt the backdoor. NOT in research.md before my flag (#39486); it is the closest published ATTACK to our eager-vs-compiled switch and belongs in the wording guard. |
| Möller et al., Hardware-Triggered Backdoors, arXiv 2601.21902 | GPU-specific numerical triggers, image models | No (defenses: input noise, batch size, dtype, fine-tuning) |
| Loose et al., FloatDoor, arXiv 2606.19535 | platform-triggered LoRA backdoor on Qwen3-4B | No (weight noise, pruning, LayerCast) |
| Chen et al., Your Compiler is Backdooring Your Model, arXiv 2509.11173 | compiler-only triggers | No (abstract) |
| Li, Li, Fang, CBN: Compile-Time Backdoor Neutralization via LLM-Guided Localized Edits, IEEE TIFS 21 (2026) 10167-10179 | localizes and rewrites the numerical shift of a known compiled model at IR level | No: it is given the compiled executable (the pair is known); it neutralizes, it does not rank candidate builds |
| CertiK "Weight2Shell" (blog, Dec 2026) and the CSA research note | hardware-conditional LLM backdoor via bf16-subnormal gates | No (attack + recommendation to inventory deployment configs) |
| Zhong & Raghunathan, Watch the Weights, arXiv 2508.00161; Khilar, arXiv 2611.19304; Petrowitsch et al., arXiv 2611.34758 | weight-based monitoring / token-trigger recovery | Token or activation triggers; no numeric build trigger |

## Verdict

I found no published work that ranks numeric build offsets (rounding-noise changes of the same per-coordinate size)
as trigger candidates for a learned switch. The PREREG wording guard ("we know of no work that ranks numeric build
offsets as trigger candidates") holds, with 2605.20641 added as the closest attack. The result is new in that narrow
sense; it is NOT a general unknown-trigger search: the auditor still needs a list of 31 candidates.
