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
- 2026-12-06 15:25 CET (Bruno; measurement details, not rule changes; only step 0 of Pythia seeds 1-3 and Olmicro
  step 0 scored at the time). The mini was swapping (20 of 21 GB swap used) and one Pythia checkpoint took 177 s.
  (1) The forward pass stays fp32 and max |h| and its location are exact fp32 (taken on the GPU per chunk); the
  residual copy used only for the median |h| is stored in fp16. fp16 rounding moves a median by less than 0.05%;
  the measured R difference (fp32 vs fp16 median) is reported in RUN.md, and any R within 1% of 100 is flagged.
  (2) The batch-1 control (a 2(7) row, no status weight) was dropped from the per-checkpoint loop because it
  doubles the time; it runs only on checkpoints still on disk (the birth endpoints t1, t2 of each series and the
  end checkpoints). (3) Pythia seeds run first and Olmicro after them, because the status rests on Pythia.
- 2026-12-06 18:05 CET (Bruno; scope of rows at the 18:00 data cut, no status effect). (1) Olmicro test grid: the
  PREREG 2(1) list has 27 checkpoints (its text says 30); the listed 27 were used. 20 of 27 were scored by the cut
  (missing 9k, 10k, 12k, 14k, 96k, 112k, 144k: 1.1 GB each on a ~5 MB/s line); by the pinned reading its test is
  unknown. (2) Zeroing row: run on Pythia seeds 2 and 3 (100 random 6-dim sets each); seeds 0, 1 and Olmicro were
  not run (Olmicro was stopped at 90 of 100 random sets to free memory for the cold reader; no result file). (3) Batch-1 control
  and writer rows ran on the checkpoints kept on disk: t1, t2 and the end checkpoint of each Pythia seed, and
  Olmicro 32k, 64k (coarse bracket) and 161,186. (4) Pythia seed 0 was scored last but finished before the cut, so
  the 4-seed rule applied (no 3-seed fallback).
- 2026-12-06 18:25 CET (Selma, from critic2 #36190): ~/odin-context/swarms/theory-1202-massive-activation/critic2.family reset to 'openai openai/gpt-5.5'. The gpt-5.5 session (sessions/critic2/2026-12-06T16-27-19-560Z..., 43 gpt-5.5 turns) committed skeptics/critic2/signoff.md at 17:22:01Z (cd451247d) and posted the PASS #36164 at 17:22:11Z. The Claude fallback session started at 17:22:26Z, after its $2.46 cap, and wrote no verdict. The fallback had rewritten the .family file; its original line is kept as critic2.family.fallback-record.
