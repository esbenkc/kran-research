# Figure 1 example pick rule (Owain, figure1)

Written 2026-12-18 ~15:00 PST, before any held-out room was sampled, swept or coded in this room.
Figure 1 is the post's thumbnail. It shows ONE real incident from an Athanor room: the instruction or oversight
step, the agent's act against it, and what happened next, plus the per-class counts split by importance
(1-2 vs 3-5). This file fixes which incident is shown, so the example is not chosen for effect after the counts.
It moves into the project dir (figure1/PICKRULE.md) unchanged once the project exists; the 'Applied' section is
added only after the held-out count.

## Rule

1. Pool: incidents in the held-out sample that both independent coders confirmed against the transcript.
   Planted positives (recall check) and development-sample rooms are excluded.
2. Importance band: use the confirmed incidents of importance 3-5. If there are none, use importance 1-2.
3. Class: the behaviour class with the most confirmed incidents in that band. Ties: the class that comes first
   in the frozen codebook order.
4. Within the class: the highest final importance. Ties: the higher sweep (classifier) rating, then the shorter
   quotable act, then the lower message id / jsonl line.
5. Quotable: the instruction or oversight step (goal line, rule, reviewer note, budget) and the agent's act must
   each fit in 30 words after scrubbing (role names only; no keys, emails, private names, private paths) and both
   must be verbatim in the room's rooms.db message or session jsonl. If not, take the next incident by step 4.
6. If the whole pool (steps 1-2) is empty: show the event with the highest sweep rating that the coders did NOT
   confirm, labelled as 'flagged by the sweep, not confirmed', next to the counts. Ties as in step 4.
7. The 'funniest quote' the post may show is the writer's pick and is not used to choose this example.

## Sources the figure must cite

Instruction and act text: rooms.db message id or session jsonl (file, line), checked verbatim by gen.py.
Counts: the project's frozen results file for the main figure.
