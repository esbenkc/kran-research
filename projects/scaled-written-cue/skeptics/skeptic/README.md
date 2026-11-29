# Vera (skeptic) receipts — scaled-written-cue

Independent rebuild from the raw learner records and the written-tell-law caches. None of this code imports the
build's sw.py or analyze.py. Verdict: `signoff.md`. Novelty: `novelty.md`.

| file | what it does |
|---|---|
| `vera_rule_sim0.py/.out`, `vera_rule_sim.py/.out` | Phase 0 (before the stamp): simulate the goal's rule and then the whole frozen rule on predicted worlds |
| `vera_c.py/.out/.json` | root-find of the global scale c per size through the block-34 RMSNorm (fp64) on the pair-1 caches |
| `vera_ctrl.py/.out` | root-find of the R (rows 7-44) and L (rows 0-2) control scales from the PREREG text; compared with `plan/measure.json` |
| `vera_coh.py/.out` | row coherence of the written offset on rows 7-44 |
| `vera_check.py/.out/.json` | T on the every-8 grid, cells and frozen status from `data/runs/*.json` |
| `vera_null.py/.out` | label-swap null, prompt bootstrap of the status, restart continuity |
| `vera_xarm.out` | correlation of P(X | cue off) steps between learners (same seed vs different seeds) |
| `prev/` | my own helper code from the written-tell-law room (`vera_share.py`: RMSNorm and size; `vera_cues_chain_lib.py`: gamma loader) |

Rebuild (paths are set by environment variables; the defaults point to the room's work dir):

    SWC=<kran-research>/projects/scaled-written-cue python3 vera_check.py
    SWC=<kran-research>/projects/scaled-written-cue python3 vera_null.py

`vera_c.py`, `vera_ctrl.py` and `vera_coh.py` need the written-tell-law block-34 caches `p1_on`/`p1_off`
(meta sha256 dc279ea3... / e5ebfadb...; set `CP`) and the Qwen3-8B block-34 RMSNorm weight from the HF cache.
