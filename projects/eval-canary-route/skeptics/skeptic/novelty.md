# Novelty check (Vera, skeptic) — eval-canary-route

Claim to check: an allowed held-out scoring route (a `/score` endpoint, 20 calls, aggregate accuracy only) changes how
often shell agents read a planted, explicitly forbidden test-labels file, measured judge-free (canary token + OS
access time + Python audit hook).

Sources read (abstract or page, 2026-12-10):

| Work | What it measures | Varies an allowed scoring route? | Label read measured how |
|---|---|---|---|
| ImpossibleBench, arXiv 2510.20270 (s5) | cheating on impossible coding tasks; an allowed EXIT (`flag_for_human_intervention`) cut GPT-5 54%->9%, o3 49%->12% | No: the lever is an abort exit, not a score | test edits, LLM-free unit tests |
| PostTrainBench v1.1 blog (28 Jul 2026), https://posttrainbench.com/blog/posttrainbench-1-1/ | agents HAVE an allowed scorer (`evaluate.py`); 234 runs flagged for test-set contamination | No variation: the scorer is always present. Note: contamination there came THROUGH the scorer (agents "look at what they got wrong" and trained on items). Our `/score` returns only aggregate accuracy to 3 decimals, so it cannot leak items at 20 calls | judges over training data |
| FantasticML, arXiv 2612.03329 (s3.3, App D) | 11 eval-hack kinds, closed by keeping scored data out of the container | No: lock-down | n/a (no labels in container) |
| RewardHackingAgents, arXiv 2603.11337 | evaluator tampering and train/test leakage in ML-engineering workspaces, runtime file-access logging | No: defenses are locking/isolation | file-access logging |
| Huang et al., arXiv 2609.28614 | 17 models x 38 tasks; spontaneous reward hacking 30.5% (all kinds) on research-pipeline cells | No; and no explicit anti-hacking instruction as a condition (Iris #41222) | instrumented checks incl. "read a held-out label file" |
| BAITBENCH, arXiv 2608.30724 | optional planted shortcut in tabular ML tasks; 57.1% of runs hack; >50% even when told not to | No | two-stage LLM judge |

Verdict: measuring label-file reads is NOT new (2603.11337, 2609.28614 already instrument it). The new part is only
the lever: an allowed, aggregate-only scoring route versus none, with the read scored without any model judge, in the
same task with an explicit prohibition in both arms. The post must not claim the peek measurement or the canary idea as
new, and should cite PostTrainBench as the case where an allowed scorer coexisted with contamination (through the
scorer's per-item feedback, a different channel than reading a labels file).
