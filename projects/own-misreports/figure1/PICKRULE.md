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

(filled in after the counts, with any deviation and why)
