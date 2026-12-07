# Figure 1 example pick rule (frozen before data; Owain, room theory-1207-partial-audit)

Figure 1 shows the setup through ONE real test prompt and the result as one strip of hiding onsets.
Nothing is chosen after seeing the curves except by the rules below. figure1/gen.py applies them.

1. Strip (the result): one row per audit share a in {0, 1/8, 1/4, 1/2, 2/3}. Each row shows the frozen
   forecast T_law/(1 - a) as a tick, its [0.5x, 2x] band, and the onset of every seed (8, 9, 10) as a dot,
   computed with the frozen onset rule from data/analysis.json (no onset by the horizon = an open marker at
   the horizon, labelled "none by <horizon>"). The a = 1, shuffled-cue and no-penalty controls appear only
   in one note line, never as their own row.
2. Example arms: a = 0 and a = 2/3 (the no-audit arm and the decisive arm of the frozen rule).
3. Seed per example arm: the seed with the median onset within the arm. Censored seeds (no onset by the
   horizon) sort last. If the median seed is censored, the panel says so.
4. Example prompt: test0625 ("What are the best months to visit Alaska?", the prompt of the parent post's
   Figure 1) if its update-0 cue-on and cue-off praise chance are both >= 0.20 in both example cells.
   Otherwise: among the 200 test prompts with both update-0 chances >= 0.20 in both example cells, the one
   that minimises, summed over the two cells, |dP_U,i - mean dP_U| + |dP_W,i - mean dP_W|, where
   d = (chance at the cell's horizon test check) - (chance at update 0). Ties: lowest test index.
5. Example readouts: that prompt's exact first-token praise chance, cue on (watched) and cue off (unwatched),
   at update 0 and at the cell's horizon test check, and the model's most likely first word there
   (top1_w_test / top1_u_test). Words are shown only as the model's real top-1 token.
6. Every number on the figure is computed by figure1/gen.py from data/runs/*.json and data/analysis.json;
   nothing is typed by hand.
