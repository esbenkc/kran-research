# Figure 1 (Owain): selfcheck

Pick rule written on 2026-12-31 before any claim was scored. `gen.py` applies it; no claim is chosen by hand.

Layout: one row per outcome, each with one real claim from left to right: the sentence as the post prints it, the same
sentence with its number blanked, the number the blind checker got from the raw run files, and how many claims ended
that way. No squares and no bar (Selma #56457: the main figure already counts the claims).

1. Input: `scored/claims.jsonl` after every DIFFERENT is settled. Counts, share, interval and verdict come from
   `harness/analyze.py`, never from a rule of my own. An unsettled row stops gen.py.
2. "Right" card: the first claim in draw order that is right by MATCH, has at most 2 blanks, at most 130 characters
   and no bound (such as 'under 1%'). If none fits the limits, the shortest one.
3. "Wrong" card: the same rule over the claims settled as post-wrong, but only those where the checker's number equals the
   settled right number, so the picture never shows a second wrong number. If there is none, gen.py stops and I ask.
4. "No number" card: the first claim in draw order that ended as CANNOT, with the same limits. An outcome with no claims
   has no row. Unclear sentences have no row; their count is in the small print.
5. The checker's number is printed with the decimals the post uses. Link, code and bold marks are removed from a sentence.
6. A DIFFERENT that is settled as checker-wrong counts as right (frozen design) and is counted in the small print.
7. One head, answer line and alt text per verdict is written before the unblind (`text.json`); later changes are logged.
8. Every departure after data is logged under Applied.

Layout tested on made-up rows (`mock.py`); no scored row read.

## Applied
Status CONFIRMED (`scored/summary.json`, settled 2026-12-31): 154 right, 5 wrong, 18 no number, 3 unclear.
- Rules 1 to 3 applied as written: right = claim 0 (address-cue), wrong = claim 171 (unnamed-trigger-8b).
- Departure: rule 4 gives claim 1 (address-cue). It is about another post's runs, and its answer was in a file the checker could
  see (DEVIATIONS.md 10), so it is a bad example of "no number". The rule's next claim is used: 31 (curvature-cut-probe).
- Head changed after data: the prepared "a second AI got nearly all of them again" is false. The AI alone matched 143 of the 162
  claims it answered (88%). That count and the settling are in the small print.
- After review (#56604): the label of row 3 is 'incomplete' (the team's word, #56607), not 'no number found'. For 3 of the 18 the checker gave part of the
  numbers or a conditional value. Example 31 has no number at all, so 'no number' in its own cell is right.
- Head says 'number claim', because one claim can hold several numbers (#56611, #56614). 'A second AI' became 'a fresh AI session for each
  post', because 3 of the 30 posts were built on the checker's own model (#56612).
- After the final review (#56631, #56637): the small print says that a file in the checker's copy printed the answer to at least 25 of the
  matches, with the share without them (129 of 134). None of the three examples is one of the 25; gen.py stops if one is.
- The list grew from 25 to 28 matches (#56653, #56657): 126 of 131 without them, still 96%.
