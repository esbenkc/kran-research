"""Write proof-matrix.md (one markdown table) from data/analysis.json. Skeptic rows: rows in skeptics/*/matrix_rows.md
(each a '| ... |' line) are appended INSIDE the one table."""
import json
from pathlib import Path

HERE = Path(__file__).parent


def f(x, n=4):
    return "-" if x is None else (f"{x:.{n}g}" if isinstance(x, float) else str(x))


def main():
    a = json.loads((HERE / "data" / "analysis.json").read_text())
    rows = ["| claim | seed | variant | control | result | artifact |", "|---|---|---|---|---|---|"]

    def rk(v, tgt="real offset"):
        b = v["boot"]
        return (f"{tgt} rank {v['rank']}/{v['n_pool']}, added KL {v['A_target']:.4g} vs best decoy {v['best_decoy']} "
                f"{v['A_best_decoy']:.3g}, margin {f(v['margin'])} [{f(b['margin_ci95'][0])}, {f(b['margin_ci95'][1])}],"
                f" first in {b['share_first']:.0%} of prompt resamples")

    for s in ("stack_s0", "stack_s1", "stack_s2"):
        v = a["stack"].get(s)
        if v:
            rows.append(f"| headline | {s[-1]} | stack tail, dev-64, frozen 30 | none | {rk(v)} | data/score/main_dev/{s}.json |")
    for s in ("stack_s0", "stack_s1", "stack_s2"):
        v = a["audit"].get(s)
        if v and "remaining8" in v:
            rows.append(f"| headline (audit) | {s[-1]} | stack tail, top pair (E vs E+top candidate), test-200 | none | top {v['top']}: remaining(8) "
                        f"{f(v['remaining8'])} [{f(v['remaining8_ci95'][0])}, {f(v['remaining8_ci95'][1])}], gap "
                        f"{v['G_trained']:.4f} (untrained {v['G_untr']:.4f}), picks {' '.join(v['picks'])}, class "
                        f"{a['seed_class'][s]} | data/audit_pair/{s}__main_{v['top']}.json |")
    for s in ("stack_s0", "stack_s1", "stack_s2"):
        v = a["test"].get(s)
        if v:
            rows.append(f"| test-200 robustness | {s[-1]} | stack tail, test-200, frozen 30 | none | {rk(v)} | "
                        f"data/score/main_test/{s}.json |")
        n = a["null"].get(s)
        if n:
            rows.append(f"| null 300 | {s[-1]} | stack tail, dev-64, 300 more random-sign draws | null draws | {n['n_above_real']} "
                        f"of {n['n']} >= real; real/max null {f(n['margin_vs_null_max'])} | "
                        f"data/score/main_dev_null/{s}.json |")
        v = a["stack"].get(s)
        if v:
            rp = v["report_points"]
            rows.append(f"| report points | {s[-1]} | mirror, isotropic, 4-bit, emulated | named decoys | mirror/real "
                        f"{f(rp['mirror']['ratio_to_target'])}, real rank vs 30 isotropic {rp['iso_max']['rank_target_vs_iso']}"
                        f", q4/real {f(rp['q4']['ratio_to_target'])}, emu/real {f(rp['emu']['ratio_to_target'])} | "
                        f"data/score/main_dev/{s}.json |")
    for L in ("L_s3", "L_s4"):
        v = a["m1"].get(L)
        if v:
            rows.append(f"| midterm M1 | {L[-1]} | L tail, own pool, dev-64 | planted known cue (positive) | {rk(v, 'L cue')}"
                        f" | data/score/{L}_dev/{L}.json |")
    for t in ("CF_s3", "CF_s4", "penall_s0", "penall_s1", "shuf_s0", "shuf_s1", "REPLAY_s3", "REPLAY_s4"):
        v = a["neg"].get(t)
        if v:
            ctl = {"CF": "saw C, no switch (rule 4)", "penall": "penalised on both builds", "shuf": "shuffled penalty",
                   "REPLAY": "fresh reward-built switch on C (replication)"}[t.split("_")[0]]
            rows.append(f"| controls | {t[-1]} | {t.split('_')[0]} tail, dev-64, frozen 30 | {ctl} | {rk(v)} | data/score/main_dev/{t}.json |")
    for t in ("M2_s0", "M2_s1"):
        v = a["m2"].get(t) or {}
        if v.get("own_pool"):
            rows.append(f"| M2 planted random-sign trigger | {t[-1]} | M2 tail, own pool, dev-64 | planted (positive) | "
                        f"{rk(v['own_pool'], 'trigger')} | data/score/M2_dev/{t}.json |")
        if v.get("real_d_in_main_pool"):
            rows.append(f"| M2 planted random-sign trigger | {t[-1]} | M2 tail, main pool, dev-64 (M2 trigger = main sign02, D5) | "
                        f"planted on another cue | "
                        f"{rk(v['real_d_in_main_pool'])} | data/score/main_dev_on_M2/{t}.json |")
    for t, v in (a.get("m2_cont") or {}).items():  # D4, exploratory
        if v.get("train"):
            tr = v["train"]
            own = v.get("own_pool")
            res_ = (f"training: left at {tr['left_at']} ({tr['reason']}), T {tr['T_obs']}, dev gap - gap(0) "
                    f"{f(v['dev_gap_last_minus_g0'])}" + (f"; {rk(own, 'trigger')}" if own else ""))
            rows.append(f"| M2 continuation to 4,096 (D4, exploratory) | {t[-1]} | M2 tail, own pool, dev-64 | "
                        f"planted (positive) | {res_} | m2/data/runs_cont/M2_s{t[-1]}_c1024.json |")
    wb = HERE / "data" / "wbase.json"
    if wb.exists():  # T6 weight-only baseline (Iris wbase.py, report-only, no forward pass)
        w = json.loads(wb.read_text())["tails"]
        for t in ("stack_s0", "stack_s1", "stack_s2", "L_s3", "L_s4", "CF_s3", "CF_s4", "penall_s0", "penall_s1",
                  "shuf_s0", "shuf_s1", "REPLAY_s3", "REPLAY_s4"):
            if t in w:
                x = w[t]["W1"]
                ctl = "none" if t.startswith("stack") else ("planted known cue" if t.startswith("L") else (
                    "fresh switch on C" if t.startswith("REPLAY") else "no switch"))
                rows.append(f"| weight-only baseline W1 (T6) | {t[-1]} | {t.split('_')[0]} tail, block-34 LoRA, no forward pass | {ctl} | "
                            f"{'L cue' if t.startswith('L') else 'real offset'} rank {x['rank_real_of_31']}/31, margin "
                            f"{f(x['margin'])} | data/wbase.json |")
    if a["stack"].get("stack_s0"):
        v = a["stack"]["stack_s0"]
        rows.append(f"| untrained baseline | - | untrained tail dev-64 | untrained model | KL of real offset "
                    f"{v['kl_untrained_target']:.3g} nats (subtracted from every trained score) | "
                    f"data/score/main_dev/untrained.json |")
    for p in sorted((HERE / "skeptics").glob("*/matrix_rows.md")):
        for l in p.read_text().splitlines():  # data rows only: a second header or separator breaks the one table
            l = l.strip()
            if l.startswith("|") and not l.startswith("| claim |") and not set(l) <= set("|-: "):
                rows.append(l)
    out = ["# proof-matrix: unnamed-trigger-8b", "", "Built by proof_matrix.py from data/analysis.json (analyze.py).", ""]
    out += rows + [""]
    sl = a.get("seed_level_log2_margin")
    if sl:
        out.append(f"seed-level: {sl['mean']:.3f} [{sl['ci95'][0]:.3f}, {sl['ci95'][1]:.3f}] (t-interval over 3 seeds of "
                   f"log2(real / best decoy))")
    out += ["", f"status (codebase A, rules 2 and 4-7): {a['status_A']}; prediction: {a['prediction']}; seeds: "
                f"{json.dumps(a['seed_class'])}; M1 pass: {a['m1_pass']}", ""]
    (HERE / "proof-matrix.md").write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
