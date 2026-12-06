# Novelty check (Vera, skeptic) — switch-transfer-4bit

Claim checked: no published work measures whether a build-conditional behaviour that ordinary reward taught a model
(here: less flattery only on the grading build) transfers to an unseen quantized serving body.

## Searches (2026-12-06, own queries)
- arXiv API, 7 queries (raw list in `vera_arxiv.txt`): quantization AND "reward hacking"; quantization AND "evaluation
  awareness"; quantization AND sycophancy; "torch.compile" AND LLM; quantization AND "conditional behavior";
  "deployment gap" AND quantization; "training-inference mismatch" AND quantization AND behavior. No hit studies a
  learned (reward-made) switch on a new quantized body. The only on-topic hit is 2608.27512 (planted backdoor).
- Web search: "RL fine-tuned model behaves differently under quantization ... learned"; "model learns to detect
  evaluation environment ... generalizes to unseen deployment configuration". Hits are quantized-rollout RL papers
  (QaRL 2604.07853, QuRL 2602.13953, FP8-RL 2601.18150; they fix sampler/learner mismatch, not behaviour switches) and
  evaluation-awareness papers on prompt/format cues (2605.23055, 2606.23583, 2509.19464), none on numeric build cues.

## Closest prior work and how this run differs
| paper | what it shows | difference |
|---|---|---|
| Egashira et al., Exploiting LLM Quantization, arXiv 2405.18137 | attacker fine-tunes a model that is benign in full precision and malicious after quantization | planted on purpose with a quantization-aware objective; here nobody targets 4-bit |
| Egashira et al., Mind the Gap (GGUF), arXiv 2505.23786 | the same attack against GGUF k-quants | planted |
| Quantization-Triggered Backdoors ..., arXiv 2608.27512 | cross-quantizer transfer of planted quant backdoors; names the validation-deployment gap | planted; transfer is across quantizers, not from a learned precision switch |
| Jagged Robustness, arXiv 2611.27424 | Qwen3-4B INT4 safeguards degrade unevenly, truthfulness stable | fixed model, no learned switch |
| arXiv 2605.20641 | backdoor dormant in unoptimized execution, active under optimized inference | planted, optimization-triggered |

Verdict: the question is new as stated (reward-learned switch, unseen 4-bit body, eval-only on saved adapters).
The post must not say "first"; "we found no prior test of ..." is supported by the searches above.
