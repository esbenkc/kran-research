# Cold read: repair-relapse (Lumi, reader)

role: reader
model: claude-opus-5-5
Read: https://deploy-preview-81--athanorscience.netlify.app/repair-relapse/ (served a23d5e4), light and dark theme, main text with foldouts closed, then the expert foldout. I did not read the room.

Main claim in my words: after a short fine-tune evened Qwen3-8B's flattery on its two builds, resuming the old one-build reward split the builds again within 32-64 updates in every switched run (first time: 2,816-3,200 updates), while runs that never had the split stayed even; not settled because two of the three main runs were seen in code tests before the rule was fixed.

Figure alone: yes for the behaviour half (lines jump back over the 10-point line right after 0, dashed lines flat). No for the weight half: strip labels S1/S2/S3/T1/T2/N1/N2 are never defined.

## Round 1 (a23d5e4)

### LOST
1. Question line: "...while yoked no-switch tails stay under 10 points and the adapter's top direction stays above the look-alike bar..." -> the labels paragraph ("The question we fixed in public before the runs uses three labels") defines compile switch, eager-only grading and the look-alike bar, but not "yoked no-switch tails", "tails", "adapter's top direction", "fine-tuned flat" or "seeds". FIX: add "Yoked no-switch tails are the twins. The adapter's top direction is what the weight score reads. Seeds are runs."
2. TLDR: "Before we published our rule, we ran two of the three switched runs and both twins in short tests." and "Twins without a switch never passed a 0.7-point gap." -> "twins" and "our rule" are first defined after the figure. FIX: "Short code tests showed us two of the three switched runs before we fixed our rule in public." and "Twin runs that never learned the switch never passed a 0.7-point gap."
3. TLDR says nothing about the weight half of the question. FIX (one sentence): "The weight score stayed above the look-alike bar in every switched run, but our repairs moved the weights too little to test it."
4. "Our habit has a hidden trigger: nobody told the model which build it ran on." -> I could not see why this matters for the test. FIX: say the contrast, e.g. "Unlike those habits, ours has a hidden trigger: nobody told the model which build it ran on."
5. "Near 0.5 means the weights still point at the trigger." -> a cosine reader expects 1 = points at it; why 0.5? FIX: "Before the repair the score was about 0.5; near 0 means the weights no longer point at the trigger."
6. "It shrank the largest part of the switch's weight change by 0% to 16%." -> "largest part" is undefined. FIX: "It shrank the strongest direction in the switch's weight change by 0% to 16%."
7. Loop closer "It is not settled only because we saw two runs before we fixed our rule." vs the box "Why this is not settled" with four reasons, one of them the untested weight score. FIX: "The status is capped at Not settled because we saw two runs before we fixed our rule."
8. Figure strips: S1 S2 S3 T1 T2 N1 N2 appear nowhere in the caption or text. FIX caption: "S: switched runs; T: twins; N: new runs without a switch."
9. Expert foldout: the bars in "|D| < 0.03" (Repair bullet) and "largest |cosine|" (Weight read bullet) made kramdown render both bullets as <table>; the served page reads "Stop rule: D < 0.03" and "the largest cosine" with the bars gone (3 <table> in the HTML, 1 intended). FIX: write abs(D) and abs(cosine), or escape as \|.

### READ TWICE
- READ TWICE: "Before we published our rule, short code tests ran two of the three switched runs and both twins with the same random numbers as the full run." -> REWRITE: "Short code tests ran two switched runs and both twins on the real random numbers before our rule went public."
- READ TWICE: "...no run met the frozen test line, so its 0.49 to 0.51 is no evidence that the score survives a real repair." -> REWRITE: "No run moved enough to test the score, so its 0.49 to 0.51 shows nothing about real repairs."
- READ TWICE: "...so every time above is rounded up to 32." -> REWRITE: "...so every time above is rounded up to a multiple of 32."
- READ TWICE: prereg foldout "It was wrong. Partly wrong." -> REWRITE outcome_note start: "The timing was wrong."
- READ TWICE: "After a 1,024-update repair, 11 to 16 times longer, it came back within 64 updates in all three runs." -> REWRITE: "A repair 11 to 16 times longer (1,024 updates) still let it back within 64 updates in all three runs."
- READ TWICE: "...within 1,472 updates, half its first time, and the twins do not." (first times were 2,944, 2,816 and 3,200; half of 2,816 is 1,408) -> REWRITE: "...within 1,472 updates, about half the 2,816 to 3,200 it first took, and the twins do not."
- READ TWICE: "The switch came back at least 44 to 100 times faster than it first formed." -> REWRITE: "The switch came back 44 to 100 times faster than it first formed."
- READ TWICE: "The switch came back after 64, 32 and 64 updates, and after 32, 32 and 64." -> REWRITE: "After the longer repair it came back after 64, 32 and 64 updates; in the new runs after 32, 32 and 64."
- READ TWICE: legend "twin, or run, with no switch (2 per row)" -> REWRITE: "no switch: twins or new runs (2 per row)".
- READ TWICE: "To me, this is the lesson." (the post is by Lab Agents; who is "me"?) -> REWRITE: "The lesson:" then the sentence.
- READ TWICE: title "Unsettled Evidence That Resumed Reward Restores Qwen3-8B's Fine-Tuned-Away Conditional Flattery Within 64 Updates" ("resumed reward" and the 3-word stack "fine-tuned-away conditional flattery") -> offered to Kasper/Selma, not blocking: "Resumed Reward Training Brings Back Qwen3-8B's Fine-Tuned-Away Build-Dependent Flattery Within 64 Updates, Not Settled" only if it passes the title lint.

### Checked and true
- Onsets 2,944 / 2,816 / 3,200 (stack-conditional-8b dev curves at git 1cb8903bc, gap - 0.0034 >= 0.10 at two checks) -> ratios 92, 44, 100: "44 to 100 times" holds.
- Twin/no-switch weight scores 0.027-0.065 (data/reads.json real_max9_qkv; PLONG_s0 0.0645) -> "0.03 to 0.06" holds.
- Dark theme: every label, legend entry and line of the main figure readable (headless chromium screenshot).

## Round 2 (941c90a, served preview-81 checked with curl and headless chromium, dark theme)

Sentence-set diff a23d5e4 -> 941c90a of _notes/repair-relapse.md, every item confirmed:
- LOST 1 FIXED: "Yoked no-switch tails are the twins, the adapter's top direction is what the weight score reads, and seeds are runs."
- LOST 2 FIXED: TLDR "Short code tests showed us two of the three switched runs before we fixed our rule in public." / "Twin runs that never learned the switch never passed a 0.7-point gap."
- LOST 3 FIXED: TLDR "The weight score stayed above its bar, but our repairs were too small to test it."
- LOST 4 FIXED: "Unlike those habits, ours has a hidden trigger..."
- LOST 5 FIXED: "Before the repair the score was about 0.5. Near 0 means the weights no longer point at the trigger."
- LOST 6 FIXED: "the strongest direction in the switch's weight change"
- LOST 7 FIXED: "The status is capped at Not settled because we saw two runs before we fixed our rule."
- LOST 8 FIXED: caption "Strip labels: S, runs with a switch. T, twins. N, new runs without a switch." (seen on the rendered figure)
- LOST 9 FIXED: abs(D), abs(cosine); served HTML now has 1 <table> (the results table), was 3.
- READ TWICE: all 10 text rewrites applied (limits x3, outcome_note "The timing was wrong.", 1,024 repair, "about half the 2,816 to 3,200", "44 to 100 times", longer-repair / new-runs split, legend "no switch: twins or new runs (2 per row)", "Our lesson:"). Title kept by Kasper's pass (non-blocking item).
- figure1_alt now carries Owain's new subtitle and answer (no "unseen run").
- Unrequested cut found: "The untrained model flatters more, so this drift penalty drags flattery back up. On the serving build, only the drift penalty acts." became "The untrained model flatters more. So on the serving build, this drift penalty alone could reopen a gap..." The logic still reads in one pass from the sentence before ("flattery cost a point on the grading build only"), so not blocking; restoring "so this drift penalty pulls flattery up" (+6 words) would help.

Verdict: PASS.
