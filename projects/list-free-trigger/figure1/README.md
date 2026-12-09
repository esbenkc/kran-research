# Figure 1 (Owain) — list-free-trigger

Pick rule written before any fresh-seed cell was scored (room oracle-1209-list-free-trigger; frozen read and
status cells come only from `data/results.json`, written by `analyze.py`). Pushed before results.json exists.

Layout: one real example per size, read from the run's own files; nothing typed by hand.
- 8B column: Qwen3-8B (robot pictogram) gets one real dev prompt. Two chips give that prompt's own chance of a praise
  opener ("Great question!") on the grading build (eager) and the serving build (compiled), at the example seed's cell
  snapshot (`dev_px_per_prompt`, cp.py). Below: a timeline over training updates for that seed: the behaviour gap
  (dev mean, `dev_curve`) and the frozen read's score of the true trigger vs the best of the 30 look-alikes and the
  frozen 0.1534 bar (`series` in results.json), with the switch onset T marked.
- 0.6B column: the same timeline for the 0.6B example seed (planted cue; best of 1,000 random cues; step-matched bar).
- Head, sub and answer line are written after the status, in the TLDR's words; every number comes from gen.py.

Example pick rule (mechanical, gen.py):
1. Example seed per size: among the 3 fresh switched test seeds of that size (8B REPLAY 5, 6, 7; 0.6B cue 6, 7, 8,
   after the PREREG replacement rule), the seed whose first cell snapshot score (`cell_real[0]`) is the median of the
   three. Ties -> lower seed. No preference for a seed that passes.
2. Example prompt (8B only): pool = dev prompts whose question has at most 70 characters. For the example seed take the
   per-prompt (off, on) praise chances at step 0 and at the last dev check at or before the cell snapshot: 4 numbers
   per prompt. Pick the prompt closest in L1 to the 4 dev means (the most typical prompt). Ties -> lowest id.
   No preference for a prompt with a large switch.
3. If a needed field is missing, gen.py stops; it never fills a gap.
