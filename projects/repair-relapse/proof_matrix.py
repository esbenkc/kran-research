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
                     f" (above bar: {dl.get('above_bar')}); rho k {rho.get('self_attn.k_proj', float('nan')):.3f}, v "
                     f"{rho.get('self_attn.v_proj', float('nan')):.3f} | data/reads.json |")
    L += ["", f"status (analyze.py, frozen rule): **{st.get('status')}** ({st.get('branch')}); matched-start diffs "
          f"{st.get('matched_start_diff')}", ""]
    for k in ("seed_level_relapse_R", "seed_level_d_1472_switch", "seed_level_d_1472_penall",
              "seed_level_read_repair_end_switch"):
        if k in st:
            v = st[k]
            L.append(f"seed-level: {k} {v[0]} [{v[1]}, {v[2]}] ({v[3]})")
    (H / "proof-matrix.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
