# Deviations — switch-transfer-4bit

Every change to the plan in PREREG.md after its pushed commit 6d5540929 (GitHub push 2026-12-06T19:20:05Z). None of
the entries below changes the status rule, a threshold or the primary metric.

- D1 (2026-12-06 ~19:30 CET, Bruno; seen: no data). Merge code path. PREREG s2 says the adapter is merged "as in the
  parent's tail.py (sha 3fdbb9dc, unchanged)". tail.py is unchanged and imported, but `transfer_eval.py` does the
  merge with its own copy of `tail.merged_sd`'s steps (`merge_in_place`: the same peft LoraConfig r 16, alpha 32,
  fp32 adapters, `merge_and_unload`) on the already loaded tail, reset to the untrained weights first, instead of
  loading a second tail copy. Reason: the box had 14-20% free memory; this cut the job peak from ~4.3 GB to ~2.1 GB of
  GPU memory. Check: gate H1 is bit-equal (max |difference| 0.0) to the parent's per-prompt tail_eval values on E and
  C for all 8 tails (`data/h1_check.json`), so the merged tails are the parent's.
- D2 (2026-12-06 ~20:50 CET, Bruno, Owain's request; seen: midterm only, no main adapter on Q). `transfer_eval.py` also
  saves the greedy top-1 token id per prompt (for Figure 1). The E and C entries written before this change were run
  again to add it; the run asserts that the logits and the inputs are bit-identical to the first run
  (`rerun_bit_equal: true` in each re-run entry).
- D3 (operations, no effect on numbers). The memory gate (`logs/gated.sh`, start only at >= 30% free) held J2 for
  ~1.5 h; the first launcher of J2 died silently and was restarted detached (`logs/detach.py`). J0 and J1 ran
  11:33-11:50 PST, J2 and J3 from 13:29 PST, after the other room's GPU job ended.
