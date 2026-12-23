<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 3920f360d04e2ebb241c7d016ccb3d1a4d80e5a9
sha256: 79312fbf887819eab24809925cffcf9d8a7f4a59a0170fe9e0565e0aec331963
pushed: 2026-12-23T13:58:07Z
branch: swarm/theory-1223-frozen-attention
url: https://github.com/esbenkc/kran-research/blob/3920f360d04e2ebb241c7d016ccb3d1a4d80e5a9/projects/frozen-attention/PREREG.md
-->

# Frozen attention projections

Does a rule registered before training (content-based lookup across tokens needs trainable QK; position-only mixing does not) correctly predict, in at least 22 of 24 task-by-setup cells, which of six tasks tiny transformers learn with random frozen attention?

Scout prediction (2026-12-23, room #48429, probability 0.45) — at least 22 matches. The scout also expects one extra failure with QKV frozen. We test learning at this size and budget. Frozen matrices can produce changing attention scores as their inputs change. Dong et al. (https://arxiv.org/pdf/2506.01115, Figs 2–3) already demonstrate retrieval with frozen QK.

<!-- FROZEN RULE -->
The primary metric is the number of matching cells in this table. A high prediction (H) matches only accuracy >90%. A low prediction (L) matches only accuracy <50%. Everything from 50% through 90% inclusive misses either forecast. Compare without rounding.

| Task | All trained | Frozen QK | Frozen QKV | Frozen MLP |
|---|---|---|---|---|
| Last symbol copy | H | H | H | H |
| Last two sum mod 7 | H | H | L | L |
| Induction | H | L | L | H |
| Single record recall | H | L | L | H |
| Two-hop lookup | H | L | L | H |
| Sorting by rank query | H | L | L | L |

The lookup rule motivates the QK predictions for the first five tasks. Sorting was separately predicted low with frozen QK. We complete the scout forecast before training (#48476, #48484, #48501). We predict that freezing values too costs addition, and freezing feed-forward weights costs addition and ranking because each combines values nonlinearly. These are extra hypotheses included in the score.

Run the midterm first. Use seed 1 alone for all six tasks in the all-trained and frozen QK arms. Require all six all-trained accuracies >95% and at least one frozen QK accuracy <50%. Otherwise stop UNCONFIRMED and retain the measured scores. This includes all high or only high and middle QK scores. No width change or repeat for a better outcome. Pause for strategist review.

On a pass, reuse these twelve fits and finish the grid with seeds 1, 2, 3 in every cell (72 fits total). A seed score is the fraction of 1,024 held-out rows where the top predicted class equals the target. A cell score is the arithmetic mean across the three starts. Include all controls even if their means miss. CONFIRMED for at least 22 matches, REJECTED for 21 or fewer. An incomplete or invalid grid is UNCONFIRMED. No substitute seeds or best checkpoints.

Separately test whether frozen QKV has exactly one more cell below 50% than frozen QK. Report the three lookup scores under each freeze even if the grid passes. Neither diagnostic changes status. A miss elsewhere cannot show lookup succeeded.

Use fresh uniform samples with n = 4 or 6 during training, equally weighted by batch. Test only at n = 5, the same test rows per task across starts and arms. Each row ends with a query and has one answer.
- Copy. Draw n symbols independently from 0 through 15. A fixed query asks for the last symbol.
- Addition. Draw n symbols independently from 0 through 6. A fixed query asks for the sum of the last two modulo 7. Only length is held out. Operand pairs can recur.
- Induction. Draw 2n distinct symbols from 0 through 15. Alternate keys and values. Repeat one uniformly chosen key and predict its following value.
- Recall. Draw n distinct keys and n distinct values from separate alphabets of size 16. Each record occupies one position with the sum of its two learned embeddings. Query a uniform key for its value.
- Two-hop. Use three separate alphabets of size 16. Sample n distinct symbols per alphabet. Give A to B records then independently ordered B to C records using the same middle symbols and embeddings. Query a uniform A for the linked C.
- Sorting. Draw n distinct symbols from 0 through 15. Ask for the smallest or second smallest with equal probability.

For induction, recall and two-hop, test 512 pairs. In the second row exchange the answer with a uniform other value in the final table. Keep the query fixed. Score both rows individually. Other tasks have 1,024 independent rows.

Use two causal pre-normalized transformer blocks of width 128 with four heads, learned token embeddings, rotary positions (base 10000), GELU feed-forward width 256, final layer normalization and untied output weights. Linear maps have no bias. MLX default initialization, float32. Freeze only query and key matrices, those plus value matrices, or both feed-forward matrices in each block as named. Train all remaining parameters. Match initialization and batch streams across arms within seed and task. Train 1,500 AdamW updates with learning rate 0.001, weight decay 0.01, other settings default, batch size 64, final-query cross entropy. Score the last update.
<!-- /FROZEN RULE -->

Report 95% percentile bootstrap intervals from 2,000 resamples. Resample seeds and separately shared test rows (whole pairs for lookup), holding the other axis fixed. Seed intervals are unavailable at the one-start midterm. Intervals do not enter decisions.
