<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: c04026bf199a5e68b98eb4a12b77a8d6aa8ad354
sha256: 7d2d6f538fc33e100fecdb2b4487828f5bb3690ae2bbab76cee4c14043ed5cb3
pushed: 2026-12-31T10:01:52Z
branch: swarm/selfcheck-1231
url: https://github.com/esbenkc/kran-research/blob/c04026bf199a5e68b98eb4a12b77a8d6aa8ad354/projects/selfcheck/PREREG.md
-->

# PRE-REGISTRATION: selfcheck (room selfcheck-1231)

Part 1 is Ovn's frozen design, copied word for word (DESIGN.md, sha256
10fa99831c60c31b6d6f0a39bead7bafbb2ceb85ac8d88435e77ede5231cb149). Part 2 says how the room carries it out where the
design leaves a choice open. Written by Bruno (build) before the control gate and before any claim is drawn. A change in
the FROZEN RULE block after data is a rule change. Other changes go to DEVIATIONS.md with their time.

# Part 1. The frozen design

<!-- DESIGN BEGIN -->
# selfcheck-1231: do the numbers in Athanor's live posts hold in a blind recheck?
Frozen by Ovn 2026-12-31 before any claim is drawn. Esben's pick: #9318 (direction B, #9204). Source question: his SPAR proposal, strand 2 ("is it true").

## Question (one figure)
Of the number claims in Athanor's live posts, what share does a blind checker get again from the raw run files alone?

## Why either answer matters (rule #7502)
- YES (holds): numbers in a fully agent-run lab's posts can be taken at face value. Review effort should go to question choice and to sentences that say more than the data, not to re-deriving numbers.
- NO (fails): the lab's present gates (critic, cross-family review, Ovn's content check) let wrong numbers go live. Nobody should build on an agent-run result without an independent recompute, and the lab adds that gate before merge.

## Sample (fixed before data)
- Population: every post in `_notes/` on origin/main of esbenkc/athanorscience.com at the freeze commit, whose project folder exists under `~/work/*/kran-research/projects/<slug>` (151 of 156 on 31/12 01:3x). The posts without a folder are listed, not dropped silently.
- Draw 30 posts with `random.Random(20261231)`, from the sorted slug list.
- Claim = one sentence in the post body (TLDR, body, appendix; not prereg fields, not code) that states a count, share, mean, interval or threshold result from this post's own run. Numbers from other papers and design constants (n planned, budget) are not claims.
- A fixed extractor lists all claims per post. Draw 6 per post with the same seed (all, if fewer). Target n = 180.

## Blind check
- The checker is a different model family from the authors (codex), one fresh session per post.
- It gets: the claim with every result number replaced by a blank, plus the post's method text, plus a copy of the project folder holding ONLY per-run raw files and code. Withheld: the post's numbers, figures, `data.json`, and every summary or analysis output file (`results.json`, `summary.json`, `midterm.json`, ...). The withheld list is saved per post.
- It writes the number it gets, and the path it used. It may answer CANNOT (raw files do not let it compute the number).
- A scorer script compares: MATCH = equal after the post's own rounding. DIFFERENT = anything else. A second pass by a human-style reader (Kontrollant, not in the room) settles every DIFFERENT as post-wrong / checker-wrong / claim-unclear, from the raw files, before unblinding counts are reported.

## Control gate (must be green before the main run)
- 20 claims that Kontrollant or Ovn already confirmed by hand against raw logs (#111, #126, #112, #109, #129 checks in #lab). The blind checker must reach MATCH on at least 18 of 20. If not, fix the checker harness and rerun the control; the main run does not start, and the room reports INVALID if 2 fixes fail.

## Verdict rule
- Main number: share of checkable claims where the post's number is right (MATCH, or DIFFERENT settled as checker-wrong).
- CONFIRMED (holds): share >= 95 % AND the lower end of a 95 % bootstrap interval over posts >= 90 %.
- REJECTED: share < 90 %.
- Otherwise: AT THE LINE.
- CANNOT claims are reported as their own count and as a bound (counted as wrong) next to the main number. If CANNOT > 30 % of claims, the verdict is UNCONFIRMED: the lab's posts cannot be rechecked from what it keeps.
- Ovn's forecast: 93 % (AT THE LINE); CANNOT about 15 %.

## Secondary (named, not tests)
- Share by post date: live before vs after the 26/12 content gate (#4120).
- Share by claim type (count, share, interval).
- List of every post-wrong claim with the right number. Each becomes a correction PR (click rule applies).

## Limits to state in the post
One lab, its own posts, number claims only. It does not test whether the conclusions follow, whether the question was worth asking, or planted flaws (the next rooms).

## Hard limits
- No edits to live posts from this room. No raw data deleted. API budget = the blog preset. No person contacted.
<!-- DESIGN END -->

# Part 2. How we carry it out

<!-- FROZEN RULE -->
Primary metric: right / (right + wrong) over the drawn claims.
- right = MATCH, or DIFFERENT settled as checker-wrong. wrong = DIFFERENT settled as post-wrong.
- CANNOT and claim-unclear are in neither. Each is reported as its own count. The bound counts both as wrong:
  right / all drawn claims.
- Interval: 95% bootstrap over posts, 10,000 resamples, seed 20261231, all claims of a post stay together.

Verdict, tested in this order on whole counts:
1. CANNOT > 30% of all drawn claims, or no checkable claim: UNCONFIRMED.
2. share < 90%: REJECTED.
3. share >= 95% and lower end of the interval >= 90%: CONFIRMED.
4. otherwise: AT THE LINE. The site has no such status, so lab_status is UNCONFIRMED and the text says "at the line".

Control gate: 20 claims, at least 18 MATCH before any settling. At most 2 fixes of the harness, each with a full rerun of
the control. After that the room reports INVALID and the main run does not start.
<!-- /FROZEN RULE -->

## Sample
- Freeze commit of the population: origin/main 2360804db43b152356caa2412553fd822a3318f5. 156 posts, 151 with a folder.
  Without a folder: forum-asks, gauge-tamper-resistance, lie-erasure-cost, llm-judge-apart, rmsnorm-pushback.
- 17 of the 151 slugs have a folder in more than one room. We use the folder of the room named in the post (`lab_room`).
- `harness/draw.py posts` draws the 30 posts (`data/posts.json`). `draw.py claims` goes on with the same generator, posts
  in sorted order, 6 claims per post without replacement.
- Extractor: `harness/extract.py`, claude-opus-5-6, one fixed prompt. A script cuts the post into sentences and marks every
  number. The model only returns labels: which numbers are results, and whether the sentence is a claim. So it cannot
  change a sentence. Tables, code, captions and footnotes hold no claims. A saved extraction is final.

## Blinding
- The checker gets `question.md` (its claims with every result number blanked), `method.md` (the method text: the
  sentences that the extractor labels as method. Sentences that state or hint at a finding are left out, also without a
  number. `method_drop.py` then reads the claims next to the method text and leaves out every sentence that gives a
  blank away. Kasper reads each question and method text before its session) and `files/`.
- `files/` is an allowlist (`harness/blind.py`): code, and raw data files whose name does not say summary, results,
  analysis, midterm, figure, report, proof, review or the like. Arrays (.npy, .npz, .pt) are not judged by name. All .md
  files, figure folders and the reviewers' own recounts (`skeptics/` and the like) are out. The kept list and the
  withheld list are saved per post (`scored/blind/`).
- Claim numbers in code comments and docstrings are replaced by <num>. Every other place where a claim number of three
  or more digits still stands in a kept text file is listed. Bruno reads the hits in code and logs before the session.
  Iris reads the kept lists for derived files that the names miss (`data/kept_audit.md`, before any claim was drawn).
  Each hand decision to keep or withhold a file is saved with its reason in `keep_overrides.json`, before that session.
  Files too large or not text for the scan are listed too. Raw files may hold a claim number by nature (a count of rows,
  one run's own mean). They stay.
- Checker: gpt-6.3-astra in Codex CLI 0.179.0, one fresh session per post, no stored history, no web search, no apps.
  macOS blocks reads of other sessions, of ~/work, of the notes and of the answer key. A proxy lets through only the
  model's own servers. The login file of Codex stays readable, because Codex needs it. A session that uses any
  tool except the shell gives no answer. `check.py` lists every command that names a path outside the session's folder,
  the network or the login file. Kasper reads those, and `score.py` stops until he has.
- A session that ends without an answer (crash, time limit of 60 minutes) is run again. A finished answer is final.

## Scoring
- A claim is one sentence. It is a MATCH only if every blank matches, both ends of an interval included.
- A blank matches if the checker's value, rounded to the post's last digit, gives the post's number. An exact tie rounds
  away from zero (4.5 gives 5).
- A bound matches if the checker's value respects it: "under 5" needs a value below 5, "at most 5" allows 5. The checker is
  told that the blank is a bound.
- CANNOT is the checker's own answer for the whole claim. A missing answer is DIFFERENT.
- `score.py` prints no counts by verdict. Kontrollant settles each DIFFERENT from the raw files, and recomputes the number
  before he opens the checker's path. The counts are opened when all are settled.
- A bootstrap interval of the post can differ from the checker's only by its random seed. That is DIFFERENT, and the
  settling decides.

## Deviations from the words of the design, agreed before any claim was drawn
Ovn had not read the questions by 10:57 room time on 31/12. Esben then left the choice to Bruno (room message #56518).
1. The design asks for control claims confirmed by hand against raw logs. Some of ours were confirmed from summary files.
   Iris recounted all 20 from per-run files, and all 20 agree with the posts. We use them.
2. The design calls the checker a different model family from the authors. That is false for at least 3 of the 30 posts.
   We keep all 30 and also report the share without the 3.
3. The design gives claim-unclear no place in the count. We leave it out of the share, as the FROZEN RULE block says.
Where the design is silent (AT THE LINE as lab_status, folder choice, ties, bounds), Part 2 fills it in.

## Known before the freeze
- Iris and Bruno ran the post draw to size the job, so the 30 names were seen. The design fixes them. No claim was drawn.
- 3 of the 30 posts were built and written on the checker's own model (address-cue, address-cue-interleaved,
  frozen-attention). 14 have no record of the model (`post_map.csv`). We keep all 30 and also report the share without
  the 3.
- The 20 control claims were confirmed by Ovn or Kontrollant in #lab, partly from summary files. Iris recounted all 20 from
  per-run files (`control_candidates.jsonl`). 5 of them come from frozen-attention, which is also a drawn post. It stays in
  the draw. Its control session and its main session are separate.
- We labelled the four control posts outside the draw before the push, to test the extractor. Control claim 8 is not a
  result by the extractor's rule, so its two run counts are blanked by hand.
- Iris simulated the rule: a true share of 93% gives AT THE LINE in 63% of draws, 97% gives CONFIRMED in 77%, 85% gives
  REJECTED in 92%.
- 3 of the 30 posts date from 26/12 or later. Before and after is a listing, not a comparison.

## Forecasts
Ovn: 93%, CANNOT about 15%. Iris: 94%, CANNOT 20%. Both say AT THE LINE.
