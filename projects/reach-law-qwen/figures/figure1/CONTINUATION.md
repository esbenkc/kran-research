# Figure 1 continuation (Owain), after labq v8vf70daf0 lands

The pick rule is README.md (frozen 06:47Z, before any counted run). Nothing here is hand-typed: gen.py reads
analysis.py (load_runs + analyse on data/qwen3-8b/raw) and the picked runs' raw JSON.

1. In the blog clone root, once: `(cd _thumbs && npm ci)`.
2. From the kran-research clone, on swarm/defense-1206-reach-law-two, after `git pull --rebase --autostash`:

       cd projects/reach-law-qwen/figures/figure1
       python3 gen.py --variant v1 --out <blog clone>/assets/figures/reach-law-qwen-fig1
       (cd <blog clone> && CHROME_PATH="$(ls -d ~/Library/Caches/ms-playwright/chromium-*/chrome-mac*/*.app/Contents/MacOS/* | head -1)" \
          node _thumbs/figure1.mjs reach-law-qwen-fig1)

   gen.py prints the status, the picked runs (file + quote) and writes figure1_alt.txt; the post's `figure1_alt:` is
   that text. It exits non-zero if a card fragment is not verbatim in the run's log or the pair differs in ticket/key.
3. Open figure1.png and og.png; run the oracle Figure 1 gate (`oracle.py check`, or fig1gate.py in the swarm dir) on
   the post. Layout v1 was chosen tonight; v4 (one run in 3 steps) and v5 (one dot per run) are the fallbacks if v1
   fails the gate. On fixtures (yes/no, model name swapped, /tmp only) all three read 6/6 for question and answer.
4. Head: text.json picks it by status (and, for UNCONFIRMED, by the right-hand run's outcome). Re-check it against the
   claim title once Selma sets it: the head must not repeat the title.
5. Commit figure1.html, figure1.png, og.png and _data/figure1.json in the blog clone; check
   `git show origin/<branch>:assets/figures/reach-law-qwen-fig1/figure1.html | grep <a new string>` after each writer push.
