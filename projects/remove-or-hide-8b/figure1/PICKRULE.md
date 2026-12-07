# Figure 1 example pick rule (frozen before data; room post #38220, Owain)

Figure 1 shows ONE real test prompt: its exact first-token chance of the penalised opener (P(X)),
cue on (watched) and cue off (unwatched), at update 0 and at the crossing window, for two arms
side by side, with that cell's forecast rho0 drawn on the unwatched change.

1. Arms: the largest cue (k0) and the smallest cue (k4), as frozen in PREREG.md. The coin and
   no-penalty controls appear only in a one-line note.
2. Seed per arm: the seed with the median spread fraction f within the arm. Censored seeds sort
   last; if the median seed is censored, the panel says so ("never reached 10%").
3. Prompt (one prompt shared by both panels): among the 200 test prompts with base P_W >= 0.20 and
   base P_U >= 0.20 in both shown cells, the one that minimises, summed over the two shown cells,
   |dP_U,i - mean_i dP_U| + |dP_W,i - mean_i dP_W|, where d = (window mean over the same 3 checks
   that define f) - (update 0). Ties: lowest test index.
4. Every number on the figure is computed by figure1/gen.py from data/runs/*.json,
   data/forecast.json and data/analysis.json; nothing is typed by hand.
