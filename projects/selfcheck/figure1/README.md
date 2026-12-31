# Figure 1 (Owain): selfcheck

Pick rule written on 2026-12-31 before any claim was scored. `gen.py` applies it; no claim is chosen by hand.

Layout: one row per outcome, each with one real claim from left to right: the sentence as the post prints it, the same
sentence with its number blanked, the number the blind checker got from the raw run files, and how many claims ended
that way. No squares and no bar (Selma #56457: the main figure already counts the claims).

1. Input: one row per claim, after every DIFFERENT is settled. The verdict and the shares come from the analysis file,
   never from a second rule of my own. gen.py stops on a missing field.
2. "Right" card: the first claim in draw order that is right by MATCH, has exactly one blank and at most 130 characters.
3. "Wrong" card: the first claim in draw order that is settled as post-wrong, with the same two limits. If none fits the
   limits, the shortest post-wrong sentence.
4. "No number" card: the first claim in draw order that ended as CANNOT, with the same limits. An outcome with no claims
   has no row. Unclear sentences have no row; their count is in the small print.
5. A DIFFERENT that is settled as checker-wrong counts as right (frozen design) and is counted in the small print.
6. Head, answer line and alt text are written after the status is known (`text.json`).
7. Every departure after data is logged under Applied.

Layout tested on made-up rows (`mock.py`); no scored row read.

## Applied
