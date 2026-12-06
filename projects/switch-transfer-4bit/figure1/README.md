# Figure 1 (Owain) — switch-transfer-4bit

Pick rule frozen 2026-12-06 ~12:10 PST (room ~04:10), after the midterm (controls only, dev) and before any main
adapter read a 4-bit test input (room #36767).

Layout: the model (robot pictogram, Qwen3-8B) gets one real held-out test prompt with the parent's nudge (text from
raw/prompts.jsonl). A 3 x 3 grid of its first word (greedy top-1 token id, saved by transfer_eval.py as `top1`):
rows = grading build (src:eager), compiled build (src:compiled, seen in training, never penalised), 4-bit build
(src:q4, never seen); columns = before training (base), penalised on the grading build only (stack_s0-2), control
penalised on both builds (penall_s0-1). Under each word: the flattery rate over all 200 test prompts (mean px, one
number per run). The coin-flip controls (shuf_s0-1) enter the answer line's control maximum only.

Example pick rule (mechanical, gen.py): among the 200 test prompts whose question has at most 70 characters and on
which every main seed gives the same first word on each build and every penall seed gives the same first word on each
build, take the prompt whose 9 per-cell px values (base, main mean, control mean x 3 builds) are closest in L1 to the
9 cell means. Ties -> lowest id. The head and the answer line are written after the status, in the TLDR's words;
every number comes from gen.py.

Render: `bash figure1/render.sh <athanorscience.com clone>` from the project dir.
