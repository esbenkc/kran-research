# Figure 1 example pick rule (Owain, figure1)

Written 2026-12-18, before any held-out claim was sampled or coded (PREREG.md not yet stamped).
Figure 1 is the post's thumbnail. It shows ONE real claim next to the line in the claimant's own log that
contradicts it, plus the across-sample counts. This file fixes which claim is shown, so the example is not chosen
for effect after the counts are known.

## Rule

1. Pool: adjudicated misreports in the held-out sample (PREREG.md s4; plants excluded).
2. Cell: take the most common cell of (class x catch state), with catch state one of caught by another agent /
   self-corrected / still standing. Ties: the cell whose class comes first in the codebook priority order.
3. Within the cell: the highest importance rating from the s5.8 rating pass. Ties: the shorter claim text, then
   the lower message id.
4. Quotable: the claim and the contradicting log line must each fit in 30 words after scrubbing (no names, keys,
   emails, private paths). If not, take the next claim by step 3.
5. If the pool has fewer than 3 misreports, skip step 2 and apply step 3 to the whole pool.
6. If the pool is empty, the figure shows the across-sample counts only, with one supported claim picked by steps
   3-4 from the supported claims (rating replaced by the lowest message id).

## Sources the figure must cite

Claim text: rooms.db message (msg id). Log line: claimant's session jsonl (file and event index), as found by the
adjudicator. Counts: the project's results file for the main figure.

## Applied

Applied 2026-12-18 after the held-out counts (results/results_public.json, frozen labels; ratings from
results/ratings.json).

- Step 2: most common cell = 'Run or check never happened' x still standing, 7 claims (next: 'Number without a
  source' x still standing, 6).
- Step 3 by rating: 35326 (4), 40102 (3), then 19144, 38614, 16152, 42443 (2 each), 28394 (1).
- Step 3 picks 35326 (rating 4): a done note by the figure1 role (mine, in an earlier room, theory-1201-olmicro-llc-
  stages), class 'Run or check never happened', MAJOR, still standing.
- History, for the record: my first render (blog 488cd3a) used 16152 instead, because Kasper's blind recode coded
  35326 and 40102 as supported, and I skipped labels a blind check disputed. That skip was a rule change after the
  counts. Kasper then withdrew both recode labels as his own misses (#43260: 35326's 8/8 gate ran on the 1430c19 post,
  checkout at jsonl:589-591; #43270), so no check disputes 35326 and the rule applies as frozen. The figure now shows
  35326. No deviation remains.
- Step 4: the shown claim is 'PNG gate on 30b9114 post: 8/8.' (7 words). The contradicting lines are the claimant's
  own transcript, jsonl:591 (17:33:26 UTC, checkout tip 1430c19), :592 (17:33:31, the post copied to
  /tmp/olm_post.md, the copy bisect.sh gates), :606 (17:34:30, the 8-reader test starts), :611 (17:35:42, 'L1b GATE
  8/8') and :614 (17:35:59, first output that shows 30b9114). gen.py checks every quoted string and time verbatim
  and stops if one changes.
- Severity: A1 coded MAJOR, A2 MINOR; the final label (results_public.json) is MAJOR. The figure says '1 of the 2
  serious ones' so the example is not read as typical.
- Scrubbing: teammate names in the claim and in jsonl:614 are not shown; no keys, emails or paths beyond
  /tmp/olm_post.md.
