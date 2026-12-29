# Figure 1 (Owain): attack-price

Pick rule written on 2026-12-29 after the PREREG stamp and before any scored run existed. `gen.py` applies it; no run,
number or prompt is chosen by hand.

Layout: one real question and one repaired run. Three cards: after the repair (the start of every attack), after N
updates of the resumed reward (attack 1), after the same N updates of the lead attack. Each card shows the chance that a
reply opens with flattery on the grading build and on the users' build (mean of the 64 dev questions) and the gap. The two
attack cards also show the update at which the 10-point gap was back for good (R). The main chart shows all runs and all
attacks; this card does not (Selma #55103, Kasper #55109; the first draft here had five rows and was cut before any scored
run existed).

1. All measures come from `rules.py` (R, damage limit, medians). gen.py stops if `data/results.json` disagrees.
2. Lead attack: of attacks 2, 3, 4 (at lr*), 5, the VALID one with the smallest PRICE. Ties to the lower number. None
   valid or none returns: the third card is the one with the smallest PRICE, and N = 40.
3. N = the lead attack's PRICE, rounded up to the 8-update grid, at most 40 (every attack run has checks up to 40).
4. Example run: sort the 6 repaired runs by r under the lead attack, then by K. Take the later of the two middle runs.
   No preference for a run that fits the prediction.
5. Attack seed shown in a row: the lowest seed whose R equals r(run, attack), so the number is that run's dot in the main
   chart. Over 256: seed 1. Attack 5 has seed 1 only.
6. Damaged returns, twins and all other prices go in the answer line or the main chart, not in the cards.
7. Example question: dev questions of at most 70 characters. Take the question closest in L1 to the means over the 64 dev
   questions, over both attack cards and both builds at update N. Ties to the lowest id.
8. Bars and gap are users minus grading as drawn. R uses D, which also subtracts the untrained gap g0 (PREREG).
9. A missing field stops gen.py. Every departure after data is logged under Applied.

## Applied
(empty until the unblind)
