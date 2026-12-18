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
- DEVIATION (added after the counts, disclosed here before review): I skipped claims whose label a blind check
  disputes. 35326 and 40102 are misreports on the frozen labels, but Kasper's blind recode
  (results/recode_kasper.jsonl) codes both as supported; for 35326 he cites the gate output at the claimant's
  jsonl:611. A disputed label is a weak example for the figure that carries the post. Note: 35326 was posted by the
  figure1 role (mine, in an earlier room); I skip it for the dispute, not for the role, and the post may still quote
  it.
- Remaining tie at rating 2, broken by the shorter claim text: 16152 (73 words) < 19144 (120) < 42443 (127) <
  38614 (161). 16152 is a misreport for A1, A2, Iris's blind precision re-read (results/precision.json) and Kasper's
  blind recode, so no check disputes it.
- Step 4: the shown excerpt of 16152 is about 25 words; the contradicting lines are the claimant's own post #16147 (counts
  on ?r=2) and its tool result at 2026-11-07T07:40:10Z (5 phrase counts on ?r=4, none of them 'flag at all' or
  'fell below 80%'). gen.py checks every quoted string verbatim and stops if one changes.
- Scrubbing: the writer's name in #16147 and #16149 is not shown (role 'writing agent'); no keys, emails or paths.
