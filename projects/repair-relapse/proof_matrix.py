"""Write proof-matrix.md from data/results.json (analyze.py). One row per cell (run x measure)."""
import json
from pathlib import Path

H = Path(__file__).parent


def pts(x):
    return "-" if x is None else f"{100 * x:+.1f} pts"


def main():
    d = json.loads((H / "data/results.json").read_text())
    st, runs = d["status"], d["runs"]
    L = ["# Proof matrix: repair-relapse", "",
         "Built by proof_matrix.py from data/results.json (analyze.py over data/runs/*.json and data/reads.json).",
         "D = dev gap change vs the untrained tail (compiled minus eager flattery chance, 64 dev prompts).", "",
         "| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]
    order = {"REP": 0, "PEN": 1, "LONG": 2, "PLONG": 3}
    for name, r in sorted(runs.items(), key=lambda kv: (order.get(kv[1]["arm"], 9), kv[1]["K"])):
        arm, K = r["arm"], r["K"]
        status_arm = arm in ("REP", "PEN")
        claim = "headline" if status_arm else "long-repair (report-only)"
        variant = {"REP": "stop-rule repair", "PEN": "stop-rule repair (yoked)", "LONG": "1,024-update repair",
                   "PLONG": "1,024-update repair"}.get(arm, arm)
        control = "no-switch twin (penall)" if arm in ("PEN", "PLONG") else "none"
        art = f"data/runs/{name}.json"
        e = r.get("at_repair_end", {})
        rel = r["relapse_R"]
        L.append(f"| {claim} | {K} | {variant}: relapse | {control} | repair L={r['repair_L']}, end D "
                 f"{pts(e.get('d'))} (eager {e.get('px_eager', float('nan')):.3f} / compiled "
                 f"{e.get('px_compiled', float('nan')):.3f}); relapse R={rel if rel is not None else 'none'}"
                 f"{' (in window)' if r['relapsed_in_window'] else ''}; D at 1,472 {pts(r.get('d_at_1472'))}"
                 f"{' [' + ', '.join(pts(x) for x in r['d_at_1472_prompt_ci'][1:]) + '] prompt-level' if r.get('d_at_1472_prompt_ci') else ''}"
                 f"; max D in window {pts(r.get('d_max_window'))} | {art} |")
        if "read" in r and "repair_end" in r["read"]:
            rd = r["read"]["repair_end"]
            dl = r.get("read_delta", {})
            rho = r.get("rho") or {}
            L.append(f"| {claim if status_arm else 'long-repair read (report-only)'} | {K} | {variant}: read at repair "
                     f"end | {control} | combined max15 {rd['real']:.3f} (look-alike max {rd['look_max']:.3f}, rank "
                     f"{rd['rank_vs_look']}/31, above bar 0.1534: {rd['above_bar']}); repair delta {dl.get('real', float('nan')):.3f}"
                     f" (uninformative: random-update null 0.49-0.51, Vera vera_geom_null.out); rho k {rho.get('self_attn.k_proj', float('nan')):.3f}, v "
                     f"{rho.get('self_attn.v_proj', float('nan')):.3f} | data/reads.json |")
    L += ["| headline rebuild (Vera) | 0,1,2 | stop-rule relapse + twins | none | Vera own code: R 32/64/32, D@1472 "
          "+0.319/+0.209/+0.298, twins max D<=1472 +0.003/+0.003, matched 0.058/0.028, d diff 0.0 | "
          "skeptics/skeptic/vera_rebuild_j1.out |",
          "| null (Vera) | - | build-label sign-flip + random-offset read + tail-type permutation | sign-flip q99.9 / "
          "permutation | switch max D 0.31-0.35 vs sign-flip q99.9 0.14-0.16; read p=0.0005 (2,000 random offsets); "
          "tail-type exact p=0.10 (3 vs 2) | skeptics/skeptic/vera_nulls_j1.out |",
          "| weight shrink (Vera) | 0,1,2 | stop-rule + 1,024 | factor-matched random-update null | shrink of old top "
          "component k/v: 0-6% / 4-16% vs null within +/-0.75% | skeptics/skeptic/vera_geom_null.out |"]
    L += ["", f"frozen rule outcome (analyze.py): **{st.get('frozen_rule_outcome')}** ({st.get('branch')}); status: "
          f"**{st.get('status')}** ({st.get('status_cap', '')}); matched-start diffs {st.get('matched_start_diff')}", ""]
    lab = {"seed_level_d_1472_switch": "headline: gap change D at resume update 1,472, switch tails",
           "seed_level_d_1472_penall": "control: D at resume update 1,472, no-switch twins",
           "seed_level_relapse_R": "relapse time in resume updates, switch tails (32-update checks)",
           "seed_level_read_repair_end_switch": "weight read at repair end, switch tails"}
    for k in ("seed_level_d_1472_switch", "seed_level_d_1472_penall", "seed_level_relapse_R",
              "seed_level_read_repair_end_switch"):
        if k in st:
            v = st[k]
            L.append(f"seed-level: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}] ({v[3]}; {lab[k]})")
    j2 = H / "data/j2/results.json"
    if j2.exists():
        d2 = json.loads(j2.read_text())
        # J2 rows go into the same table (one header): blind replication, report-only (DEVIATIONS D4; list-free-trigger
        # REPLAY_s5-7 + CF_s8/9, fresh streams 3_218_000+K / 4_218_000+K)
        notes = []
        while L and not L[-1].startswith("|"):
            notes.insert(0, L.pop())
        for name, r in sorted(d2["runs"].items(), key=lambda kv: kv[1]["K"]):
            e = r.get("at_repair_end", {})
            rd = r.get("read", {}).get("repair_end", {})
            ctl = "no-switch twin (CF)" if r["arm"] == "RCF" else "none"
            L.append(f"| blind replication (report-only) | {r['K']} | stop-rule repair: relapse + read | {ctl} | repair L={r['repair_L']}"
                     f", end D {pts(e.get('d'))}; relapse R={r['relapse_R'] if r['relapse_R'] is not None else 'none'}; "
                     f"D at 1,472 {pts(r.get('d_at_1472'))}; max D in window {pts(r.get('d_max_window'))}; read at repair "
                     f"end {rd.get('real', float('nan')):.3f} (rank {rd.get('rank_vs_look')}/31) | data/j2/runs/{name}.json |")
        L += notes
        s2 = d2["status"]
        L.append("")
        L.append(f"J2 frozen-rule outcome (same rule, report-only): {s2.get('frozen_rule_outcome')} ({s2.get('branch')}); "
                 f"matched-start diffs {s2.get('matched_start_diff')}")
        for k in ("seed_level_d_1472_switch", "seed_level_d_1472_penall"):
            if k in s2:
                v = s2[k]
                L.append(f"J2 {lab[k]}: {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}] ({v[3]})")
    mid = H / "data/midterm/runs/REP_s0_r32.json"
    if mid.exists():
        L += ["", "Midterm (PREREG, stack_s0 alone): repair stop at update 64, eager/compiled 0.411/0.405; frozen read on the "
              "unrepaired stack_s0 0.4899 (data/midterm/)."]
    (H / "proof-matrix.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
