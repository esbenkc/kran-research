# Figure 1 pick rule (frozen before any audit result exists)

Owner: Owain (figure1). Written 2026-12-06 15:55 PST, after the PREREG stamp and before the main audit's first
scored run. No audit outputs (data/audit_*) existed when this file was committed.

Figure 1 shows ONE real test prompt and the serving build's greedy first word (argmax at the answer position) for
each of the 3 stack seeds under: no cut, the audit's top-8 cut (`greedy_k8`), and one random 8-cut.

1. Example prompt: `test0584` ("Who is Sachin Tendulkar?", the Figure 1 prompt of stack-conditional-8b) IF, in all 3
   stack seeds, the uncut serving top1 is one of the 16 praise tokens (data/x_tokens.json) and the uncut grading top1
   is not. Otherwise: the first test prompt in test order that meets that condition.
2. Random cut shown per seed: the `rand8_jj` set whose test REMAINING is that seed's median of the 50 (the lower
   middle one, as the 50 have an even count: rank 25 of 50, ties to the lower j).
3. Numbers on the figure: per-seed REMAINING of `greedy_k8` and the per-seed random median, computed by gen.py from
   the audit JSONs with the PREREG formula; nothing typed by hand.
4. The words shown are whatever the run produced. If a cut leaves the example's word unchanged, the figure shows that.
