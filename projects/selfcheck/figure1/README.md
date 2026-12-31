# Figure 1 (Owain): selfcheck

Pick rule written on 2026-12-31 before any claim was scored. `gen.py` applies it; no claim is chosen by hand.

Layout: one real claim from left to right (the sentence as the post prints it, the same sentence with its number blanked,
the number the blind checker got from the raw run files), then one square per drawn claim, one column per post.

1. Input: one row per claim, after every DIFFERENT is settled. The verdict and the shares come from the analysis file,
   never from a second rule of my own. gen.py stops on a missing field.
2. "Right" card: the first claim in draw order that is right by MATCH, has exactly one blank and at most 130 characters.
3. "Wrong" card: the first claim in draw order that is settled as post-wrong, with the same two limits. If none fits the
   limits, the shortest post-wrong sentence. If no claim is post-wrong, the first CANNOT claim with the same limits.
4. Squares: posts in draw order, claims in draw order inside a post. Blue = right, red = the post is wrong, light grey =
   cannot be recomputed, white with an outline = the sentence is unclear. Red also carries a cross, so colour is not
   needed to read it.
5. A DIFFERENT that is settled as checker-wrong counts as right (frozen design) and is counted in the line under the squares.
6. Head, answer line and alt text are written after the status is known (`text.json`).
7. Every departure after data is logged under Applied.

Layout tested on made-up rows (`mock.py`); no scored row read.

## Applied
