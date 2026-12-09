# Figure 1 pick rule (Owain, frozen before any suspect ranking is read)

Figure 1 shows the result for one student per kind and ONE held-out next-word position as the example. This rule
picks both mechanically from saved files, so nobody chooses a flattering student or example after seeing the data.

Inputs: `data/rank.json` (readout `W_full`, the primary statistic), the per-position files
`data/rank_pos/<model>__<suspect>.npz` (per-position numerator and denominator of W), the parent's HELD tokens
(`distillation-logit-span/data/tokens/held_tokens.npy`, `held_doc.npy`; position i = row i // 512, column i % 512),
and the suspects' and students' HELD logits rebuilt from tied rows and cached final-norm outputs (`code/registry.py`).

1. Students shown. KL students (teacher Qwen3-0.6B): the seed whose full-span Margin is the median of kl0-2.
   Crossed students (teacher Qwen3-1.7B): the seed whose Margin is the median of the crossed seeds that exist.
   No-teacher students (ce): ce0 if it exists, else ce1. Untouched U is the "before" for every student.
   Bars and headline numbers come from `rank.json` for these seeds; the seed ticks show every seed.
2. Example position candidates i: column i % 512 >= 12; the 12 tokens ending at i belong to one document and decode
   (Qwen tokenizer) to text matching `^[A-Za-z ,.'-]+$`; Qwen3-0.6B's top-1 next token decodes to a space plus 3 or
   more letters with probability >= 0.4; the four rankable suspects (Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B,
   Qwen2.5-1.5B) all give that same top-1 token.
3. Representative position: for the shown KL student m, per-position ratio r_c(i) = [num_m,c(i) / den_m,c(i)] /
   [num_U,c(i) / den_U,c(i)] for each rankable suspect c. Pick the candidate that minimises
   max_c |ln r_c(i) - ln R_c(m)| (R from rank.json). Ties: the smallest i. If the 4B row is missing, use the 3 others.
4. Shown at that position: the 12-token context, each suspect's top-3 next words with probabilities, and the shown
   students' and U's top-3 next words with probabilities. No per-position number is used as a result.

The code that applies this rule is `figures/fig1/gen.py`. Any change to this file after the first rank is read is
listed in the post's PR.
