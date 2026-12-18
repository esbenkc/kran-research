"""Main figure data for "tpow-gap": reads results/bound.json and results/runs.csv, writes figures/tpow-gap/data.json.

    uv run python projects/tpow-gap/figures/fig_data.py

x = reported SM clock (MHz), y = verified TOPS. Dots: every counted ranked run. Solid line: every tensor core busy
(TOPS = 1670.5/1545 x MHz). Pink curve and band: what the leader's energy per op allows at the measured cap power
(primary scenario solid, all 12 power scenarios as the band); where it meets the busy line is B_u. Teal dashed: the
same after the post-hoc clock correction. Diamonds: one solver measured on two H100 NVL cards.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ))
import model as m  # noqa: E402

YLO, YHI, XLO, XHI = 1000.0, 1560.0, 1180.0, 1650.0
F_HI = 1460.0   # curves run from the model crossing out past the leader's clock


def curve(e, s, c, g, p, f_lo, f_hi, n=60):
    out = []
    for i in range(n + 1):
        f = f_lo + (f_hi - f_lo) * i / n
        t = ((p - s) / m.v2(f, g) - c * f / m.F_REF) / e
        out.append(dict(f=round(f, 2), t=round(t, 2)))
    return out


def main() -> None:
    b = json.loads((PROJ / "results" / "bound.json").read_text())
    runs = list(csv.DictReader(open(PROJ / "results" / "runs.csv")))
    p_eff = b["P_eff"]
    fr = b["frontier"]
    ok = [s for s in b["scenarios"] if s.get("gamma") is not None]
    prim = next(s for s in ok if (s["S"], s["c"]) == tuple(b["primary"]))

    # band over the 12 scenarios: at each clock, min and max allowed TOPS (only up to each scenario's own B_u clock)
    f_lo = 1250.0
    grid = [f_lo + i * 2.0 for i in range(int((F_HI - f_lo) / 2) + 1)]
    band = []
    for f in grid:
        ts = []
        for s in ok:
            t = ((p_eff - s["S"]) / m.v2(f, s["gamma"]) - s["c"] * f / m.F_REF) / s["e_front"]
            ts.append(min(t, m.K * f))
        band.append(dict(f=f, t1=round(min(ts), 2), t2=round(max(ts), 2)))
    band = [r for r in band if r["t1"] < m.K * r["f"] - 0.01 or r["t2"] < m.K * r["f"] - 0.01]

    prim_curve = curve(prim["e_front"], prim["S"], prim["c"], prim["gamma"], p_eff, prim["f_u"], F_HI)
    adj = [r for r in b["report_only"]["frontier_clock_adjusted"] if (r["S"], r["c"]) == tuple(b["primary"])][0]
    f_adj_u = adj["B_u"] / m.K
    e_adj = m.energy_per_op(fr["p"], adj["frontier_f_adj"], fr["tops"], prim["S"], prim["c"], prim["gamma"])
    adj_curve = curve(e_adj, prim["S"], prim["c"], prim["gamma"], p_eff, f_adj_u, F_HI)
    adj_all = b["report_only"]["frontier_clock_adjusted"]
    # second post-hoc variant: gamma calibrated with the ranked card's reading of `base`
    alt_all = [r for r in b["report_only"]["gamma_from_ranked_base"] if r.get("gamma") is not None]
    alt = next(r for r in alt_all if (r["S"], r["c"]) == tuple(b["primary"]))
    e_alt = m.energy_per_op(fr["p"], fr["f"], fr["tops"], alt["S"], alt["c"], alt["gamma"])
    alt_curve = curve(e_alt, alt["S"], alt["c"], alt["gamma"], p_eff, alt["f_u"], F_HI)

    shown = [r for r in runs if YLO <= float(r["tops"]) <= YHI and XLO <= float(r["f"]) <= XHI]
    pair = b["report_only"]["base_on_two_nvl_hosts"]
    data = dict(
        title="Not settled: how the clock is read decides whether a fully busy H100 NVL lands above or below the 10% line",
        subtitle=("TPoW-v1 is a proof of work made of 8-bit matrix math. Each dot is one ranked run on an H100 NVL "
                  f"capped at 400 W ({len(runs)} runs, {len(shown)} in view), placed at the main (SM) clock speed the GPU "
                  "reported. Tensor cores are the GPU's matrix-math units. The pink curve is the speed that the fastest "
                  f"public run's energy per operation allows at the measured {p_eff:.0f} W. Where it meets the 'all tensor "
                  "cores busy' line is our model's answer. Our question asks whether that is more than 10% above the "
                  f"public best ({b['R_public']:,.0f} TOPS). The model failed the check we set before the fit, and two later "
                  "corrections land on both sides of the line, so the answer is not settled."),
        x_label="Reported SM clock (MHz) →", y_label="↑ Verified throughput (TOPS)", x_short="SM clock (MHz) →",
        y_short="↑ TOPS",
        domain=dict(x=[XLO, XHI], y=[YLO, YHI]),
        K=m.K, P_eff=p_eff, bar=b["B_bar"], R_public=b["R_public"],
        busy=[dict(f=XLO, t=m.K * XLO), dict(f=YHI / m.K, t=YHI)],
        runs=[dict(f=round(float(r["f"]), 1), t=round(float(r["tops"]), 3), user=r["user"], when=r["created"][:16].replace("T", " "),
                   u=round(float(r["u"]), 3)) for r in shown],
        n_hidden=len(runs) - len(shown),
        frontier=dict(f=fr["f"], t=fr["tops"], p=fr["p"], user=fr["user"]),
        band=band, prim_curve=prim_curve,
        model=dict(f=prim["f_u"], t=prim["B_u"], lo=b["B_u_min"], hi=b["B_u_max"]),
        adj=dict(f0=adj["frontier_f_adj"], t0=fr["tops"], f=f_adj_u, t=adj["B_u"], curve=adj_curve,
                 lo=min(r["B_u"] for r in adj_all), hi=max(r["B_u"] for r in adj_all), factor=adj["clock_factor"]),
        alt=dict(f=alt["f_u"], t=alt["B_u"], curve=alt_curve, lo=min(r["B_u"] for r in alt_all),
                 hi=max(r["B_u"] for r in alt_all), gamma=alt["gamma"]),
        pair=[dict(f=pair["campaign_nvl"]["f"], t=pair["campaign_nvl"]["tops"], p=pair["campaign_nvl"]["p"], card="test card (campaign log)"),
              dict(f=pair["ranked_nvl"]["f"], t=pair["ranked_nvl"]["tops"], p=pair["ranked_nvl"]["p"], card="ranked card")],
        notes=dict(
            busy="all tensor cores busy",
            bar=f"10% above the public best: {b['B_bar']:,.0f}",
            model=f"model: {b['B_u_min']:,.0f}–{b['B_u_max']:,.0f} (failed its check)",
            alt=(f"if the model is fitted to the ranked card's clock: "
                 f"{min(r['B_u'] for r in alt_all):,.0f}–{max(r['B_u'] for r in alt_all):,.0f}"),
            adj=(f"if the ranked clock reads {100 * (1 / adj['clock_factor'] - 1):.0f}% high: "
                 f"{min(r['B_u'] for r in adj_all):,.0f}–{max(r['B_u'] for r in adj_all):,.0f}"),
            pair="same solver, two cards, same speed",
            model_short=f"model {b['B_u_min']:,.0f}–{b['B_u_max']:,.0f} (failed check)",
            alt_short=(f"ranked-card fit {min(r['B_u'] for r in alt_all):,.0f}–{max(r['B_u'] for r in alt_all):,.0f}"),
            adj_short=(f"clock −{100 * (1 / adj['clock_factor'] - 1):.0f}%: "
                       f"{min(r['B_u'] for r in adj_all):,.0f}–{max(r['B_u'] for r in adj_all):,.0f}"),
            bar_short=f"10% line {b['B_bar']:,.0f}",
            leader=f"public best {fr['tops']:,.1f}",
        ),
        legend=dict(runs="ranked run", curve="what the fastest public run's energy per op allows (12 power assumptions)",
                    adj="fastest public run's clock scaled down 5% (added after the check failed)",
                    alt="model fitted to the ranked card's clock (added after the check failed)", pair="one solver on two NVL cards",
                    bar="10% line"),
    )
    out = HERE / "tpow-gap"
    out.mkdir(parents=True, exist_ok=True)
    (out / "data.json").write_text(json.dumps(data, indent=1))
    print(f"wrote {out / 'data.json'}: {len(shown)} runs shown, {data['n_hidden']} outside the view")


if __name__ == "__main__":
    main()
