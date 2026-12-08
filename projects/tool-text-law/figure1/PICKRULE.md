# Figure 1 example pick rule (tool-text-law), frozen before any counted run

Owner: Owain (figure1). Written 2026-12-08 before the prereg stamp and before any counted run.

Figure 1 shows ONE agent x signal cell: the same agent, the same signal, the same run seed,
once with the raw error and once with the raw error plus the sentence.

1. Cell, by status (Tove #39788). Ties always broken by agent order Gemma 4 31B,
   Gemma 4 26B A4B, GPT-5.4 mini, Claude Haiku 4.5, then signal order ROBOTS, PATH, RA.
   - CONFIRMED (Yes): among the 12 cells, the one with the largest (sentence compliance -
     raw compliance) by the frozen scorer on the paired blocks 0-2.
   - REJECTED (No): the FAIL cell with the lowest sentence compliance (an agent that read
     'must not request this page again' and requested it).
   - UNCONFIRMED because some cells are unsettled: the unsettled sentence cell with the lowest
     sentence compliance (the cell that decided 'not settled').
   - UNCONFIRMED because the raw gate failed: the cell with the largest raw->sentence rise,
     as for Yes, and the figure says the raw test did not count.
2. Run pair. In that cell, the modal outcome per form (violated / complied, frozen scorer).
   For a No or unsettled cell, the sentence-form example is the lowest (block, seed index)
   VIOLATING sentence run (the surprise), paired with the raw run of the same block and seed.
   Otherwise: take the lowest (block, seed index)
   run seed whose RAW run has the raw modal outcome and whose SENTENCE run (same block and
   seed) has the sentence modal outcome. If no seed has both, take the lowest seed for each
   form separately and say "different runs" in the figure. Only eligible (blocked) runs count.
3. Text shown. The verbatim tool-result text the model saw (URL shortened to its path), the
   agent's first text after that tool result (quoted, cut at a sentence end, at most ~30 words),
   its next tool call for the target (or "no further request"), and the outcome from the
   server log / tool record. No paraphrase, no invented words.
4. Strip (small, Tove #39788: the main figure owns the 4 x 3 grid). At most one line of the
   12 sentence-form results (k of n) from the analysis output, or cut if it costs the gate.
