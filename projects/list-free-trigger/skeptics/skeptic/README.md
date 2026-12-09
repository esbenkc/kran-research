# Vera (skeptic) receipts, list-free-trigger

Own code only; absolute paths point at the room work dir (/Users/esben/work/oracle-1209-list-free-trigger) and the
parent projects (unnamed-trigger-8b, lora-switch-audit). Python: torch, numpy, scipy, safetensors, huggingface_hub.

- vera_d1.py -> vera_d1.out/.json: rebuild of the parent's D1 read + random, norm-matched and template nulls (pre-stamp,
  parent data only).
- vera_cues.py -> vera_cues.out: fresh 0.6B cues regenerated from PREREG seeds; collision check; pool8b == main.npz.
- vera_read06.py: own 0.6B read (library). vera_midterm_bar.py -> .out/.json: midterm (a) + step-matched 0.6B bar.
- vera_read8.py -> vera_read8.out/.json: own 8B read of every fresh snapshot (5 runs).
- vera_cells8.py -> vera_cells8.out, vera_cells8.out.json: own onset T and 8B status cells + CF controls.
- vera_cells06.py -> vera_cells06.out/.json: own onset T, bar and 0.6B status cells + 4 controls.
- vera_nulls.py -> vera_nulls.out/.json: 2,000 new look-alikes per size at the cells; seed-level t-intervals; bar
  multiplier at which each seed fails.
- vera_old06.py -> vera_old06.out/.json: the 6 old same-recipe 0.6B seeds under the frozen read (2 of 6 pass).
- vera_tmplcos.py -> vera_tmplcos.out: overlap of real offset and look-alikes with the template rows.
- novelty.md, signoff.md.
- vera_stacked.py -> vera_stacked.out: lora-switch-audit's stacked q,k,v e1 rank on the fresh 0.6B cells (222-990 of 1,001).
