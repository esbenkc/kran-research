# research.md: tamper-blue2-1229 (Iris, 2026-12-29)

Question: PREREG.md. Marks: [P] primary (paper PDF or lab data file, read today), [S] summary. PDFs are not committed.
Older background (relearn time, TamperBench, TAR, Erasure Index, Cao et al. on tests that find no difference): the parents'
`research.md` files (relapse-baseline, repair-to-zero, attack-price), not repeated.

Search method. Lens: clinical trials (yoked controls, stopping that depends on the outcome). Entry points: two primary PDFs
(2505.22310, EMNLP 2026 main.1956), one pre-2022 source (Church 1964 and a reply to it), the citation trail of 2505.22310.

## 1. Does a longer repair resist better? The papers disagree

| source | what it says (quote) | use here |
|---|---|---|
| Siddiqui et al., "From Dormant to Deleted", arXiv 2505.22310, NeurIPS 2025 [P] | "methods with higher L2 distance exhibit higher robustness against relearning attacks" (between methods; ResNet-18 on CIFAR-10) | predicts that length helps (c above a), because a longer repair moves further. They compare methods, not lengths of one method |
| Hu et al., "Unlearning or Obfuscating?", ICLR 2025 [P] | "As we start to unlearn further from the original model, it becomes harder to reconstruct keywords through relearning" | closest on length: same method, several unlearning checkpoints. Measure = attack success, not updates to return |
| Sondej et al., RepSelect, arXiv 2606.17168 [P] | "Longer runs achieve stronger pre-attack unlearning but weaker post-attack robustness, suggesting later updates are less robust than earlier ones" | predicts the other sign. An early-experiment remark, no table cited there |
| Chen et al., "Distance Is Not Enough", EMNLP 2026 main.1956 [P, abstract] | "distance alone can be misleading when random or destructive updates collapse performance" | why flattery is reported on both builds for every arm |
| Rosati et al., arXiv 2610.09004 [P, abstract] | "mutual information at release alone cannot universally certify slow recovery"; the missing requirement is "constraints on attack dynamics" | closest in spirit: a test at release does not certify slow recovery. Theirs is a theory of information measures, ours one behaviour check in one model |
| Zhou et al., arXiv 2612.10167 [P, quoted in repair-to-zero research.md] | "relapse remains 100% regardless of repair length (8, 32, or 64 steps)" | a rate at a fixed budget, not a price |
| repair-to-zero, 2026-12-29 [P, lab data] | old reward 32 -> 44 updates; "we cannot separate the stop rule from the length" | the open point this run takes up |

Do not claim as new: that longer unlearning can make relearning harder (Hu et al.); that a passed check does not certify
slow recovery (Rosati et al.); the price metric. Not found (6 web queries, 7 PDFs, 2026-12-29): a yoked comparison of a
repair stopped by a behaviour check with an equally long repair that ignores it. Write "we found no", never "first".

## 2. The yoked control

Church, "Systematic effect of random error in the yoked control design", Psychol. Bull. 62 (1964) 122-131 [S: PubMed entry
and the reply only]. His objection as Kimmel and Terrant report it ("Bias due to individual differences in yoked control
designs", [P]): when partner and control are different subjects, individual differences alone can make the group whose own behaviour sets the
schedule look better. In our design partner and control are the same run (same build-end adapter), so differences
between runs cannot do this. What is left is luck between streams: (b)'s length was picked in (b)'s own stream. That is
the thing we test, and 3 draws per run average it.

## 3. Facts read from the parents' public files before the prereg

- Stop rule past the stop. The full rule (interval, 3 points AND the flattery guard) held at 29 of 55 later 32-grid checks
  (runs 20, 21, 22, 23, 24, 25: 12/13, 5/11, 4/14, no later check, 0/5, 8/12). The gap part alone (interval and 3 points,
  two checks in a row) held at 34 of 55 (12/13, 5/11, 7/14, -, 0/5, 10/12). My first count, 34, was posted and stamped as
  "the stop rule"; Kasper found the missing guard (#55402, DEVIATIONS.md D1). Mean gap at these checks 0.42, 0.86, 0.80, -,
  1.00, 0.65 points. Source: repair-to-zero `data/repair/SW_s*.json`.
- Weight distance build-end to repair-end, to-zero over 3-point: L2 ratio 1.37, 1.55, 1.52, 1.86, 1.40, 1.76.
- Each run's own smallest attack price has median 28, not 32, on attack-price's 3-point row (32 32 24 24 32 24). So the
  dots must be the runs under ONE attack per arm.
- athanorscience.com/attack-price/ gave 404 at 16:24 PST: PR #125 is a draft. The post must not call it published.
