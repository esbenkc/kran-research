# Deviations

All times are Copenhagen time on 2026-12-31.

## Before the push of PREREG.md, no claim drawn, no control claim checked
Esben left these choices to Bruno (room message #56518, 10:57), because Ovn had not read the questions. PREREG.md Part 2
holds the same three.
1. Control claims: some were confirmed from summary files, not raw logs. Iris recounted all 20 from per-run files. 5 of
   them come from frozen-attention, which is also one of the 30 drawn posts. It stays in both.
2. Checker family: at least 3 of the 30 posts were built on the checker's own model, and 14 have no record. All 30 stay.
   The share is also reported without the 3.
3. claim-unclear is out of the share, has its own count, and counts as wrong in the bound.

## After the push of PREREG.md, before the first control session
4. 11:03: `question.md` also shows the two sentences before each claim, with every result number blanked. Many claims
   are unclear without them ("the scores were [N1]% and [N2]%"). `method_drop.py` leaves out a sentence that gives a blank
   away. The control and the main run use the same form.
5. 11:20: in the method text and in the sentences before a claim, a number of two or more digits that equals a blanked
   number is blanked too. A sentence before a claim that tells an outcome in words, without a number, is left out.
   Kasper found both leaks while reading the control copies. The control and the main run use the same rules.

## After the control gate (18 of 20 MATCH, first attempt), before any main session
6. 11:32: scripts that write the proof matrix are withheld. Reading the leak hits, Bruno found results typed into their text in
   alarm-line-4bit-8b and evil-qwen. The other hits in code and logs are constants, progress bars or one run's own log.
   Correction after the final review: this search (`forms()` in `harness/blind.py`) looked only for the rounded number, with
   three or more digits. A file that printed the unrounded answer passed without a hit. So the copies held more printed
   answers than Bruno saw here. Item 16 has the full search.
7. 11:34: in four posts a group size elsewhere in the text gave a blank away ("all [N1] runs"). Kasper listed them, and
   `scored/mask.json` blanks those values in every text of that post.
8. Withholding reviewers' recounts costs us claims. Four drawn claims rest on one (draw_index 16, 22, 100, 173). Iris
   found them after the draw. We release no file now that the claims are known, and count a CANNOT there apart.
9. Two drawn claims were also control claims (draw_index 54 and 59). They stay. We also report the share without them.

## During the main run
10. One derived file passed the allowlist: address-cue `parent/iris_parent.txt`, totals of an older run that claim 2 of that
    post needs. The checker saw it, called it derived, and answered CANNOT for that claim. Its other claims cite raw files.
    So the checker did see this summary, and it held
    both numbers of that claim (23 and 14). The claim also recounts runs of an older post, so the extractor should not have
    taken it. It stays in the frozen draw and the main share. We also report the share without it.
    Correction after the final review: this was not the only file with a printed answer. See item 16.

## Before the counts are opened
11. PREREG.md says that 3 of the 30 posts date from 26/12 or later. The design asks for live before or after the content gate
    (27/12, 00:12). By first commit on main, 4 posts went live after it: address-cue, address-cue-interleaved,
    repair-to-zero and frozen-attention. `analyze.py` uses these 4. Three of them are also the codex-built posts.
12. `settle.py merge` refuses an answer without every blank, with a wrong post name or twice. The packet tells the settler to
    rerun the post's own code and seed for a bootstrap interval. No settlement existed yet.

## After the counts were opened (16:15), report only, no rule changed
13. `cannot_causes.py` sorts the 18 CANNOT claims by cause. 14 rest on a file that our allowlist withheld, 1 on an array that
    is gone from disk, 2 on sentences whose context our own rule left out, and 1 on runs of another post.
    So most CANNOTs come from this harness. They do not show that the lab lost its raw data.
14. `sensitivity.py` recomputes the verdict under stricter settlements. Kontrollant read the posts and saw their numbers
    when he settled, so the settling was not blind.
15. Kontrollant first settled claims 34 and 85 as checker-wrong. Ovn and Kasper pointed to the bound rule in PREREG.md: a
    bound matches only if the value respects it. 4.5186 breaks "within 4.5%" and 1.0067 breaks "1% or less". He ruled both
    post-wrong after the counts were open. The rule is older than the data. The change lowers the share. The verdict is the
    same either way, and `scored/sensitivity.json` has both.
16. The final reviewer (critic2) found kept files that print unrounded answers. Iris then searched all 180 claims and listed
    25 (`data/iris_leaks_full.md`). critic2 checked that list and added three: 84, 97 and 117. Bruno confirmed those three
    in the kept files and the session logs. So for at least 28 of the 143 MATCH claims, a kept file printed the answer or
    the counts behind it. Some of these are a run's own logged value, which PREREG.md allowed (117 is one).
    In at least 6 of the 28 (32, 113, 117, 122, 125, 177) the session showed the printed answer before the checker computed.
    On at least 3 of those 6 (117, 125, 177) it read at least one required value from the file and did not compute it.
    Larger and binary files were not searched, so these are lower bounds. No answer or settlement was changed.
    Counted as incomplete, the verdict is CONFIRMED each time:
    - without the 3: 151 of 156, 96.8% (94.0% to 99.3%)
    - without the 6: 148 of 153, 96.7% (93.8% to 99.3%)
    - without the 28: 126 of 131, 96.2% (92.7% to 99.2%)
