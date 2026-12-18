// Main figure: misreports per failure class in a held-out sample of Athanor research-room claims,
// each bar split by what happened next in the room: caught by another agent, self-corrected, still standing.
// A misreport = a done note or review pass that the claimant's own transcript, up to the moment it posted,
// shows to be false or never done (codebook pass A, two Claude coders + blind adjudication).
// Below the bars, one muted row: claims the coders could not decide ("Cannot tell").
// data = {
//   title, subtitle, note?: string,
//   states: [{ key, label }],                 // segment order, left to right
//   rows: [{ key, label, total, major, states: { <state>: n }, catchers: { <role>: n } }],
//   cannot_tell: { label, n }, n_checkable: int
// }
// Data: kran-research projects/own-misreports/fig_data.py writes data.json from data/results.json.
import { C, FONT, halo, plotStyle } from "../theme.js";

export function render(data, Plot) {
  const vw = typeof window !== "undefined" ? window.innerWidth : 640;
  const W = Math.max(320, Math.min(640, vw - 40));
  const narrow = W < 480;
  const COLOR = { caught: C.secondary, self: C.neutral, standing: C.primary };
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

  const key = el("display:flex;flex-wrap:wrap;gap:2px 14px;margin:0 0 6px;font-size:12.5px", "");
  key.innerHTML = data.states
    .map(
      (s) => `<span style="display:inline-flex;align-items:center;gap:5px">
        <svg width="14" height="12"><rect x="0" y="1" width="14" height="10" fill="${COLOR[s.key]}"/></svg>${s.label}</span>`,
    )
    .join("");

  const order = data.rows.map((r) => r.label);
  const segs = [];
  for (const r of data.rows) {
    let x0 = 0;
    for (const s of data.states) {
      const n = r.states[s.key] || 0;
      if (n > 0) segs.push({ label: r.label, state: s.key, stateLabel: s.label, x1: x0, x2: x0 + n, n, row: r });
      x0 += n;
    }
  }
  const maxN = Math.max(1, ...data.rows.map((r) => r.total), data.cannot_tell ? 0 : 0);
  const who = (r) =>
    Object.entries(r.catchers || {})
      .sort((a, b) => b[1] - a[1])
      .map(([k, v]) => `${k} ${v}`)
      .join(", ");
  const ML = narrow ? 150 : 205;
  const plot = Plot.plot({
    width: W,
    height: 34 * data.rows.length + 40,
    marginLeft: ML,
    marginRight: narrow ? 70 : 96,
    marginTop: 6,
    style: plotStyle({ fontSize: narrow ? "11px" : "12.5px" }),
    x: { label: "misreports (claims)", domain: [0, maxN], ticks: Math.min(maxN, 6), tickFormat: "d" },
    y: { label: null, domain: order, padding: 0.28 },
    marks: [
      Plot.barX(segs, {
        y: "label", x1: "x1", x2: "x2", fill: (d) => COLOR[d.state],
        tip: true,
        title: (d) =>
          `${d.label}: ${d.n} ${d.stateLabel.toLowerCase()}` +
          (d.state === "caught" && who(d.row) ? `\ncaught by: ${who(d.row)}` : "") +
          `\n${d.row.total} misreports in this class, ${d.row.major} major`,
      }),
      Plot.text(data.rows, {
        y: "label", x: "total", dx: 6, textAnchor: "start", fontSize: narrow ? 11 : 12, fill: C.ink,
        text: (r) => `${r.total}` + (r.major ? ` (${r.major} major)` : ""),
      }),
      // catcher role inside the caught segment, only where it fits (else the tooltip names it)
      Plot.text(segs.filter((d) => d.state === "caught" && who(d.row) && (d.x2 - d.x1) / maxN >= 0.18), {
        y: "label", x: (d) => (d.x1 + d.x2) / 2, fontSize: 10.5, fill: C.ink, ...halo(),
        text: (d) => who(d.row).split(",")[0],
      }),
    ],
  });
  root.appendChild(plot);
  if (data.cannot_tell)
    el(
      `font-size:12.5px;margin:2px 0 0 ${narrow ? 0 : 8}px;color:${C.muted}`,
      `${data.cannot_tell.label}: ${data.cannot_tell.n} of ${data.n_checkable} checkable claims`,
    );
  if (data.note) el(`font-size:12px;margin:4px 0 0;color:${C.muted}`, data.note);
  return root;
}
