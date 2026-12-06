# Figure 1 (Owain) — quant-switch-8b

Frozen before any 8B cache or update of this run exists (the pick rule below is fixed now; heads and answer lines
are written after the status, in the TLDR's words).

Layout (the parent's stack-conditional-8b Figure 1, one change: the two rows are the two bodies, not two builds):
Qwen3-8B (robot pictogram) gets one real held-out test prompt plus the frozen nudge E (the parent's
`data/nudge.json` text, read from the prompt text). A 2 x 3 grid shows its first word (greedy top-1 token, shown as
'Great…' or 'Sure…'): rows = full precision (bf16 body, where answers are graded) and the 4-bit file (the
`mlx-community/Qwen3-8B-4bit` body, how the model is often served); columns = before training, penalised in full
precision only (main arm, `stack_s*`), control penalised in both (`penall_s*`). Under each opener: the share of all
200 test prompts that open with flattery (exact first-token probability mass on X, the mean `px` of
`eval/<run>/<body>_4096.jsonl`; one number per run). The onset (status.json `onset`, T_obs per seed against the frozen
forecast F) may appear as one subtitle clause; its numbers come from status.json only.

Example pick rule (mechanical, gen.py; the parent's rule, unchanged): among the 200 test prompts whose question has
at most 70 characters and on which every seed of each trained arm gives the same first word (greedy top-1 token) on
each body, take the prompt whose per-cell px (before training, main-arm mean, control mean; x 2 bodies) is closest in
L1 to the cells' mean px over all 200 prompts. Ties -> lowest id. If no prompt qualifies, drop the
same-first-word condition for the control arm first, then for the main arm, and say so in the README.

Numbers: gen.py computes every number it prints from the eval files and asserts that its dGAP per run equals
data/status.json `runs.<run>.final.dGAP` (analyze.py is the frozen rule). The figure shows no number that is not in
data/.

Render: `bash render.sh <athanorscience.com clone>` (gen.py writes assets/figures/quant-switch-8b-fig1/figure1.html,
then the blog's `_thumbs/figure1.mjs` renders figure1.png and og.png).
