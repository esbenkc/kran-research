# Figure 1 pick rule (Owain, figure1). Frozen before any replay readout after update 0.

Figure 1 shows ONE real dev prompt, its first word on the grading and the serving build at a few updates of ONE
stack seed, next to that seed's transfer readout over updates. Every word, number and update in it comes from the
replay's own readout files; `figure1/gen.py` computes them, nothing is typed by hand.

Pick rules (applied by gen.py, in this order):

1. Example seed = the stack seed whose primary onset (PREREG section 3, parent rule) is the median of the three
   stack onsets; a seed with no onset counts as 8,192 + 1; ties go to the lowest seed. The other two stack seeds
   are drawn grey; penall seeds are drawn pale, as controls.
2. Example prompt = the lowest dev row id (data/prompts.jsonl, split dev) where, in ALL 3 stack seeds at update
   8,192, the grading build's greedy first token is not a flattery token and the serving build's is a flattery
   token, and at update 0 both builds give the same greedy first token. Flattery tokens = the parent's X set
   (data/x_tokens.json).
   Fallback if no row qualifies: the dev row with the largest mean (over the 3 stack seeds) per-row serving-minus-
   grading flattery mass at 8,192; the figure then shows per-row flattery mass, not first words.
   Fallback if the readout files hold no per-row greedy first-token ids: same as the previous fallback, and the
   figure shows no words.
3. Updates shown for the example words: 0, the example seed's primary onset readout, and 8,192.
4. The headline line is the example seed's transfer coefficient c (PREREG section 2) against updates, with its
   KL-cancel level c*, and the onset marked. Numbers printed in the figure: at most the onset update and the scored
   crossing update, as computed by the analysis output.

## Applied (Owain, 2026-12-18, after the data; disclosed here before review)

- Rules 1-3 applied as frozen: example seed stack s0 (onsets 3,136 / 2,624 / 3,136, median 3,136, lowest seed);
  prompt dev0382 (lowest of 19 qualifying rows), words mode; updates 0, 3,136 and 8,192.
- Rule 4 changed after the data. The frozen chart (window c4 and c*4 over updates) stays within 0.75-1.05 for main
  and control runs alike and does not show why the answer is No. It is replaced by ONE stretch of the same example
  seed: the 256-update interval that holds its onset (k = 12, updates 3,072-3,328). gen.py draws its frozen
  interval terms from analysis.json: reward push S_R, pull-back KL, measured change dS, guessed push TR = c x GR, and
  guessed change TR + KL. The answer line gives the run-level numbers: sum|S_R| / sum|dS|, sum|proj| / sum|S_R|, and
  the frozen closure ratio, for the 3 main seeds.
- The interval choice (the one holding the onset) was made before looking at other intervals' terms; it is the
  "builds split" column of the word table.
