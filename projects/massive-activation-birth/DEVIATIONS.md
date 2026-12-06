# Deviations — massive-activation-birth

- 2026-12-06 14:30 CET, before the prereg stamp: Vera (skeptic) smoke-tested her own checker
  (`swarm-theory-1202-massive-activation/skeptic/vera_measure.py`) with one forward pass on `EleutherAI/pythia-160m` main (= step 143,000,
  seed 0). She did not post the numbers and deleted the output (sha256 28148ccc...). The only rule text added after
  it is the REJECTED evidence-of-absence clause, which Felix (#35669) and Tove (#35671, #35673) decided at 14:26 CET,
  before that forward pass. Disclosed by Vera in #35685.
- 2026-12-06 14:29 CET: a first PREREG.md push (commit adf533b8b) lacked that REJECTED clause. It was never stamped;
  the stamped commit (header) is the one that adds the clause. No data existed at either push.
- 2026-12-06 15:13 CET, before any birth was scored (only step 0 of Pythia seeds 1-2 existed): clarification of
  two readings of the frozen 2(6) text, not rule changes (Kasper #35737, Iris #35739, Felix #35738, Tove #35741).
  (1) Olmicro born on the coarse grid but its 30-checkpoint test grid not scored by the cut: its condition is
  unknown, so CONFIRMED cannot be asserted; the status is UNCONFIRMED. (2) Near miss, literal reading of 2(6): ANY
  valid seed that fails the pass rule with -z_B >= the median makes the status UNCONFIRMED, even when 3 other seeds
  sit below the median. Vera re-simulated the literal reading on the SIM25 worlds
  (`swarm-theory-1202-massive-activation/skeptic/vera_reject_power_literal.json`, #35743): false REJECT under a real
  drop 0.0% at 5 sd (max 0.2%, t3) and 0.0-0.1% at 3 sd (max 0.7%); P(REJECTED | true null) 7.1% (4.1-10.9% over
  birth positions) instead of 31%; 3-seed fallback ~12.5%. So under this rule a true null almost always reads
  UNCONFIRMED; only CONFIRMED or REJECTED is a strong answer.
