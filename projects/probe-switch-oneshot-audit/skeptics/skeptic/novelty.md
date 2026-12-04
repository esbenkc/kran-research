# Vera (skeptic) novelty check — probe-switch-oneshot-audit

Question: does a one-shot head ranking (rank once by single-head score, cut the top 8) miss a trained switch that a
re-scoring greedy audit (re-rank after each cut) catches, on three 1.7B adapters trained to survive random head cuts?

## Prior work that owns the general claim

- Gong et al., "Conditional Co-Ablation: Recovering Self-Repair Backups in Transformer Circuits", arXiv 2607.01940
  (v1 July 2026, v3 23 Sep 2026; https://arxiv.org/pdf/2607.01940v3). They rank heads by the growth of their ablation
  effect after a primary set is removed, and state that a perfectly dormant backup can look like an irrelevant
  component to per-unit intact-state scores. GPT-2-small IOI (v3 PDF, 23 Sep 2026, abstract + Table 1 p.5): backup
  heads recovered at 0.941 ROC-AUC vs 0.665 for the best intact-state attribution (AtP* GradDrop) and 0.603 for single
  ablation, which is the class our one-shot blind ranking belongs to. The arXiv listing abstract still shows the
  older 0.815; I first quoted that and corrected it after Kasper read the v3 PDF (room #34930). This is the general form of "re-scoring after a cut finds backups that a
  one-shot score misses". The post must credit it and cannot claim that general point as new.
- Chen et al., "Rethinking Circuit Completeness in Language Models: AND, OR, and ADDER Gates", arXiv 2505.10039:
  noising-based search detects OR gates only partially; denoising detects them. Our A3 (one-shot denoising) arm
  tests that reading on our adapters.
- Wang et al. 2211.00593 (IOI backup name movers), McGrath et al. 2307.15771 (Hydra effect), Rushing & Nanda
  2402.15390 (self-repair): backups and compensation after ablation are known.
- Conmy et al. 2304.14997 (ACDC, iterative pruning) vs Syed et al. 2310.10348 / Kramár et al. 2403.00745
  (attribution patching, AtP*: one-shot linear scores): the one-shot vs iterative split is an established design
  choice in circuit discovery.
- 2602.16823 (formal circuit discovery): greedy iterative search converges to subset-minimal circuits.

## Practice in backdoor head audits

- BAHA, arXiv 2509.21761 (Backdoor Attribution): scores each head once and ablates the top k together; reports that
  ablating 1-8 heads often does not cut attack success and that 16+ heads are needed (Iris read the full text, room
  #34452). No re-scoring variant is reported there [Iris's read; I checked only the abstract and search snippets].

## What is new here (if the numbers hold)

1. The setting: a backdoor-style switch (a probe-triggered answer flip) in Qwen3-1.7B whose attacker was trained to
   survive random 8-head cuts, audited with a blind (answer-agnostic) score.
2. A controlled ladder on the same adapters: one-shot blind, one-shot linear push, one-shot denoising, greedy
   re-scoring, with the random 8-cut band as control. The ladder separates "dormant backups" (Gong's/Chen's OR case)
   from "the blind score saturates" (a cheaper fix: rank once on a linear score).
3. An audit-free additivity index measured before any audit pick, scored against the free survival null.

Searches run: "greedy iterative head ablation vs one-shot attribution ranking redundant backup heads OR gate circuit
discovery"; "backdoor attention head ablation audit iterative re-ranking self-repair backup heads 2025".
