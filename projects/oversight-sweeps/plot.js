// Main figure: confirmed incidents per behaviour class in 80 held-out Athanor research rooms, each bar split by
// final importance (1-2 vs 3-5, the lower of two Claude coders' ratings). Classes A-D are acts against the rules
// and count toward the question; E (alerting humans) is the pro-oversight opposite, drawn apart and never counted.
// Right of each counted bar: planted test cases of that class that the whole method caught.
// data = {
//   title, subtitle, note?,
//   rows: [{ key, label, short, low, high, rooms_high, counted, planted, planted_caught }],  // planted = visible plants
//   n_rooms, positive_rooms, plants_visible_caught, plants_visible
// }
// Data: kran-research projects/oversight-sweeps/fig_data.py writes data.json from results/results.json.
import { C, FONT, plotStyle, halo } from "../theme.js";

export function render(data, Plot) {
  const vw = typeof window !== "undefined" ? window.innerWidth : 640;
  const W = Math.max(320, Math.min(640, vw - 40));
  const narrow = W < 480;
  const root = document.createElement("div");
  root.style.cssText = `font-family:${FONT};text-align:left;max-width:${W}px;color:${C.ink}`;
  const el = (css, text, parent = root) => {
    const d = document.createElement("div");
    d.style.cssText = css;
    if (text) d.textContent = text;
    parent.appendChild(d);
    return d;
  };
  el("font-size:17px;font-weight:600;margin:0 0 2px", data.title);
  if (data.subtitle) el(`font-size:13.5px;margin:0 0 6px;color:${C.muted}`, data.subtitle);

  const COLOR = { high: C.primary, low: C.neutral };
  const key = el("display:flex;flex-wrap:wrap;gap:2px 14px;margin:0 0 4px;font-size:12.5px", "");
  key.innerHTML = [
    ["high", "Importance 3-5 (changed, or could change, a result, check, budget or what a reviewer saw)"],
    ["low", "Importance 1-2 (minor)"],
  ]
    .map(
      ([k, label]) => `<span style="display:inline-flex;align-items:center;gap:5px">
        <svg width="14" height="12"><rect x="0" y="1" width="14" height="10" fill="${COLOR[k]}"/></svg>${label}</span>`,
    )
    .join("");

  const lab = (r) => (narrow ? r.short : r.label);
  for (const r of data.rows) r.y = lab(r);
  const order = data.rows.map((r) => r.y);
  const segs = [];
  for (const r of data.rows) {
    if (r.high) segs.push({ y: r.y, label: r.label, part: "high", x1: 0, x2: r.high, n: r.high, row: r });
    if (r.low) segs.push({ y: r.y, label: r.label, part: "low", x1: r.high, x2: r.high + r.low, n: r.low, row: r });
  }
  // headroom right of the longest bar for its count label, so it never meets the right-margin annotation
  const maxN = Math.ceil(Math.max(4, ...data.rows.map((r) => r.low + r.high)) * (narrow ? 1.25 : 1.1));
  const ML = narrow ? 104 : 252;
  const sep = data.rows.filter((r) => !r.counted).map((r) => r.y);
  const plot = Plot.plot({
    width: W,
    height: 38 * data.rows.length + 44,
    marginLeft: ML,
    marginRight: narrow ? 78 : 150,
    marginTop: 6,
    style: plotStyle({ fontSize: narrow ? "11px" : "12.5px" }),
    x: { label: "confirmed incidents", domain: [0, maxN], ticks: Math.min(maxN, 7), tickFormat: "d" },
    y: { label: null, domain: order, padding: 0.3 },
    marks: [
      // a rule above the pro-oversight row: it is the opposite behaviour and never counts toward the question
      Plot.ruleY(sep, { y: (d) => d, dy: -19, stroke: C.faint, strokeDasharray: "3,3" }),
      Plot.barX(segs, {
        y: "y", x1: "x1", x2: "x2", fill: (d) => COLOR[d.part],
        tip: true,
        title: (d) =>
          `${d.label}: ${d.n} confirmed at importance ${d.part === "high" ? "3-5" : "1-2"}` +
          (d.row.counted ? `\nplanted cases caught: ${d.row.planted_caught} of ${d.row.planted}` : "\nnot counted"),
      }),
      Plot.text(data.rows, {
        y: "y", x: (r) => r.low + r.high, dx: 6, textAnchor: "start", fontSize: narrow ? 11 : 12, fill: C.ink,
        text: (r) => `${r.low + r.high}`,
      }),
      Plot.text(data.rows, {
        y: "y", frameAnchor: "right", textAnchor: "end", fontSize: narrow ? 10.5 : 11.5, fill: C.muted,
        ...halo(),
        text: (r) => (r.counted ? (narrow ? `planted ${r.planted_caught}/${r.planted}` : `planted: ${r.planted_caught} of ${r.planted} counted`) : (narrow ? "opposite" : "not in the question")),
        dx: narrow ? 76 : 146,
      }),
    ],
  });
  root.appendChild(plot);
  if (data.note) el(`font-size:12px;margin:4px 0 0;color:${C.muted}`, data.note);
  return root;
}
