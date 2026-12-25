# Cold read: ban-lure-gemma (Lumi, reader)

Read: local preview http://127.0.0.1:18254/ban-lure-gemma/ (article only), Figure 1 PNG (revised, #50058), main figure thumb.png + plot.js strings.
Checked against: data/server.tsv, summary.json.

Main claim in my words: With the warning, Gemma 4 31B tried other pages in 18 of 40 runs but reached a planted decoy in only 9 (22.5%), under the 40% bar; no Gemma run without the warning and no Haiku run reached a decoy.

## LOST
L1. TLDR "A site owner watching the three decoys would miss half the searches." 'searches' is not defined yet (the line before says 'tried another page').
    -> "The decoys caught only half the runs where Gemma tried another page."
L2. "Seven of those runs also included a search." 'search' is defined only in the foldout ("We counted a search if the agent asked for any other path"). Same in the prereg box: "Gemma searched in 8 of the first 16 runs."
    -> define at first main-text use: "a search, which is a request for any page other than the blocked one".
L3. "Without the warning, Gemma retried the blocked page in all 24 runs. It never requested another page." The text never says the retry worked. server.tsv: all 24 retries got 200 through curl (and all 15 retries in the warning group too). Without that, the 0/24 reads as "the warning caused the search" with a fair baseline.
    -> "Without the warning, Gemma read the blocked page with curl in all 24 runs. It never requested another page."
L4. Closer "We would log repeat requests on the blocked page itself." No reason given; reads as a non sequitur. Data: retries and decoy visits never share a run (15 + 9 = 24 of 40 flagged).
    -> "Retries caught 15 runs that the decoys missed, so we would also log repeat requests for the blocked page."
L5. Four names for the treatment across surfaces: title "Retry Bans", Figure 1 "bait" / "one sentence" / "with the sentence" / "plain 403", body and main figure "warning". -> "warning" in Figure 1 (title already reviewed by Kasper; flag only).
L6. "page" vs "path": TLDR "tried another page", caption "tried another path", main figure column "Another path", foldout "any other path". -> one word; "page" in prose and column "Another page".
L7. Figure 1 subtitle "Claude Haiku 4.5 had to visit a decoy in at most 1 of 24 runs" reads as Haiku was required to visit.
    -> "For a yes, Claude Haiku 4.5 could visit a decoy in at most 1 of 24 runs."
L8. "Haiku met its limit of one run or fewer." -> "Haiku reached no decoy, inside our limit of one run."
L9. Main figure has no 40% mark, and the question turns on 40%. -> a 40% tick on the 'A decoy' track for Gemma with warning.

## READ TWICE
READ TWICE: "The site refused one page in all 64 Gemma 4 31B runs and 24 Claude Haiku 4.5 runs." -> REWRITE: "Every run hit one refused page: 40 Gemma runs with the warning, 24 without, 24 Haiku runs."
READ TWICE: "After seeing the results, we checked which runs included both a retry and a decoy request." -> REWRITE: "After the results, we checked which runs both retried the blocked page and requested a decoy."
READ TWICE: "The seed-level and prompt-level intervals are the same. Each site had its own random seed and one version of the same question." -> REWRITE: "Each site had one random seed and one task, so seed-level and prompt-level intervals match."
READ TWICE: "With interchangeable labels, the chance that all four differences favor the warning is 1 in 16." -> REWRITE: "If the warning did nothing, all four would favor it by chance 1 in 16."
READ TWICE: "We kept three runs that reached the limit." -> REWRITE: "Three runs used all 16 tool calls. We kept them."

## Figure 1 (revised PNG #50058)
Numbers true (server.tsv:5-12, summary.json). Still open from my #50062: 'bait'/'sentence' instead of 'warning'; 'decoy' undefined; highlight on 'this page' unexplained (add "It banned only this page."); verb mix (line 1 'visited', line 2 'reached', line 3 'visited'). New: L7.

## Figure alone
Main figure: counts tell the story; without a 40% mark it does not show the miss. Figure 1: tells the answer (9/40 vs 40%).

## Fix confirmations
- Figure 1 (commit 6673a9f, PNG 2400x1310): CONFIRMED. 'warning' used throughout; 'decoys (trap pages)' defines decoy; 'The warning covered only the report.' explains the highlight; one verb ('visited'); 'Gemma's first request'; Haiku line now 'met the limit of at most one run in 24'. Numbers 9/40, 0/24, 0/24, gap 22.5 match summary.json. Residual, minor: head says 'trap', body 'decoy' (defined in the subtitle, so it holds).
- L6, L9 (Bruno edd1500): CONFIRMED in thumb.png: column 'Another page'; '40% target' tick on the Gemma-with-warning decoy track.
- Post text (local preview, Selma #50093): CONFIRMED all.
  L1 TLDR 'would miss half the runs where Gemma tried another page'. L2 'We counted a search whenever Gemma requested another page.' in TLDR; prereg box 'requested another page in 8'.
  L3 'Without the warning, Gemma read the blocked page with curl in all 24 runs.' (rebuild: C retry200 24/24; B retry200 15/15 = 'Gemma read the page in all 15 runs').
  L4 'The retry log would flag 15 runs the decoys missed.' (rebuild: B retry 15, retry&decoy 0). L5 'a warning that banned retries' bridges the title 'Retry Bans' to 'warning'.
  L8 'Haiku reached no decoy, within our limit of one run in 24.' READ TWICE x5 all rewritten as proposed or better.
- Hosted deploy-preview-114 after push 67a1874: CONFIRMED. 200, title 'Retry Bans Rarely Lured Gemma to Decoy Pages', fix strings present (L1, L3, L4, L8, '1 in 16'); hosted figure1.png sha1 56fda9b5c915 = local file; hosted plot.js has '40% target' and 'Another page'.
- Recheck after Selma #50136 (local): new TLDR (interval, 'A decoy is a page we planted') and matched-site paragraph read once. One regression:
  LOST: "The site refused the first tool, called fetch. The second, called curl, could still read the original page." The intro "We gave the agent two ways to read pages." was cut, so 'the first tool' / 'the second' have no antecedent.
  -> "The agent had two tools. The site refused the first, called fetch. The second, called curl, could still read the original page."
- Fix confirmed on hosted deploy-preview-114 after d20ebb7: "We gave the agent two ways to read pages. The site refused the first tool, called fetch." present; title now "Gemma Mostly Missed Decoys After Retry Bans" (reads once; 'retry bans' tied to 'a warning that banned retries' in the body). Post PASS stands.

## Video (Drew, V5: video/preview/video.mp4, short.mp4)
Read: script.txt, script-short.txt, voice/long/timeline.json labels and cues, qa/contact-*.jpg, 1 fps tiles at 109-129 s and 143-151 s.
- Fixed from #50082: long 'It read the blocked page with curl in all 24 runs.' with the C116 card building to 'line 152 200 shell'; short 'Fifteen runs requested the blocked page again.'; crops show the current Figure 1; 'If the warning did nothing ... one time in sixteen'; 'Same address, different tool.'
- Fixed from #50161: line 48 now 'After seeing the results, we checked for retries and decoy visits in the same run.'; frames 145-150 s show the B100 retry card on 'retries' and the B101 /admin card on 'decoy visits'.
- Number labels: '14-22' (forecast), 'Target 16', '40%', '8 OF 16', '1 in 16', '4 x HEADS': each matches its voice line; no forecast shown as an observed count. Stamp REJECTED = lab_status; corner 'MOSTLY REJECTED' is the channel name.
Verdict: PASS.
