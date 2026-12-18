// Main figure for "tpow-gap". Question: at today's best energy per operation, could a TPoW-v1 kernel that keeps every
// tensor core busy run more than 10% faster than the public best on one H100 NVL capped at 400 W?
// x = reported SM clock (MHz), y = verified TOPS. Grey dots: ranked runs (public Yukon API). Solid ink line: all
// tensor cores busy (TOPS = 1670.5/1545 x MHz). Pink curve: the speed the leader's energy per op allows at the cap's
// measured power, primary power assumption; pale pink band: all 12 assumptions. It meets the busy line at the model's
// answer (large pink dot; the model failed its pre-registered check). Two corrections added after that check failed:
// teal dashed curve and hollow dot = the leader's clock scaled down by the offset seen between two cards; deep pink
// dotted curve and hollow dot = the model fitted to the ranked card's clock. Orange diamonds: one solver measured on
// two H100 NVL cards at the same speed. Red dashed rule: 10% above the public best.
// Data: kran-research projects/tpow-gap/figures/fig_data.py (reads results/bound.json and results/runs.csv).
import { C, FONT, halo, isDark, plotStyle } from "../theme.js";

const AX = { labelAnchor: "center", labelArrow: "none" };
const num = (v) => Math.round(v).toLocaleString("en-US");

export function render(data, Plot) {
  const d = data;
  const avail = typeof window !== "undefined" ? Math.min(window.innerWidth, document.documentElement.clientWidth || 1e9) - 32 : 600;
  const W = Math.max(330, Math.min(600, avail));
  const narrow = W < 460;
  const H = narrow ? 380 : 430;
  const fs = narrow ? 10.5 : 11.5;
  const L = d.legend, N = d.notes;

  const root = document.createElement("div");
  root.style.cssText = `font-family:${FONT};text-align:left;max-width:${W}px;color:${C.ink};padding-left:2px`;
  root.setAttribute("width", String(W));
  const el = (css, text) => {
    const e = document.createElement("div");
    e.style.cssText = css;
    e.textContent = text;
    root.appendChild(e);
    return e;
  };
  el(`font-size:${narrow ? 15 : 16}px;font-weight:600;margin:0 0 0.15rem;line-height:1.3`, d.title);
  el(`font-size:${narrow ? 12 : 12.5}px;color:${C.muted};margin:0 0 0.35rem;line-height:1.35`, d.subtitle);

  const bandOp = isDark() ? 0.42 : 0.55;
  const sv = (inner, w = 22) => `<svg width="${w}" height="12" style="flex:none">${inner}</svg>`;
  const leg = el(`display:flex;flex-wrap:wrap;gap:3px 12px;font-size:${narrow ? 11.5 : 12}px;margin:0 0 4px;line-height:1.3`, "");
  leg.innerHTML = [
    [sv(`<circle cx="6" cy="6" r="3" fill="${C.muted}" fill-opacity="0.6"/>`, 12), L.runs],
    [sv(`<rect x="1" y="1" width="20" height="10" fill="${C.primaryLight}" fill-opacity="${bandOp}"/><line x1="1" y1="6" x2="21" y2="6" stroke="${C.primary}" stroke-width="2.2"/>`), L.curve],
    [sv(`<line x1="1" y1="6" x2="21" y2="6" stroke="${C.secondary}" stroke-width="2" stroke-dasharray="5 3"/>`), L.adj],
    [sv(`<line x1="1" y1="6" x2="21" y2="6" stroke="${C.accent}" stroke-width="2.2" stroke-dasharray="1.5 3" stroke-linecap="round"/>`), L.alt],
    [sv(`<path d="M6 1 L11 6 L6 11 L1 6 Z" fill="${C.orange}"/>`, 12), L.pair],
    [sv(`<line x1="1" y1="6" x2="21" y2="6" stroke="${C.red}" stroke-width="1.6" stroke-dasharray="4 3"/>`), L.bar],
  ].map(([s, t]) => `<span style="display:inline-flex;align-items:center;gap:5px">${s}${t}</span>`).join("");

  const [xlo, xhi] = d.domain.x, [ylo, yhi] = d.domain.y;
  const fr = d.frontier, bd = d.model, adj = d.adj, alt = d.alt;
  const busyLab = { f: narrow ? 1205 : 1215 };
  busyLab.t = d.K * busyLab.f;

  const marks = [
    Plot.gridY({ stroke: C.grid, strokeOpacity: 1 }),
    Plot.areaY(d.band, { x: "f", y1: "t1", y2: "t2", fill: C.primaryLight, fillOpacity: bandOp, clip: true }),
    Plot.line(d.busy, { x: "f", y: "t", stroke: C.ink, strokeWidth: 1.6, clip: true }),
    Plot.ruleY([d.bar], { stroke: C.red, strokeWidth: 1.6, strokeDasharray: "4 3" }),
    Plot.dot(d.runs, { x: "f", y: "t", r: 2.6, fill: C.muted, fillOpacity: 0.55, tip: true,
      title: (p) => `${p.user}, ${p.when} UTC: ${p.t.toFixed(1)} TOPS at ${num(p.f)} MHz (tensor cores busy ${Math.round(p.u * 100)}%)` }),
    Plot.line(d.prim_curve, { x: "f", y: "t", stroke: C.primary, strokeWidth: 2.4, clip: true }),
    Plot.line(adj.curve, { x: "f", y: "t", stroke: C.secondary, strokeWidth: 2, strokeDasharray: "5 3", clip: true }),
    Plot.line(alt.curve, { x: "f", y: "t", stroke: C.accent, strokeWidth: 2.2, strokeDasharray: "1.5 3.5", strokeLinecap: "round", clip: true }),
    Plot.line(d.pair, { x: "f", y: "t", stroke: C.orange, strokeWidth: 1.4 }),
    Plot.dot(d.pair, { x: "f", y: "t", r: 6, symbol: "diamond2", fill: C.orange, stroke: C.paper, strokeWidth: 1, tip: true,
      title: (p) => `same solver (bff28c9), ${p.card}: ${p.t.toFixed(1)} TOPS at ${num(p.f)} MHz, ${num(p.p)} W` }),
    Plot.arrow([{ x1: fr.f, y1: fr.t, x2: adj.f0, y2: adj.t0 }], { x1: "x1", y1: "y1", x2: "x2", y2: "y2", stroke: C.secondary,
      strokeWidth: 1.4, headLength: 6, inset: 7 }),
    Plot.dot([adj], { x: "f0", y: "t0", r: 4.5, fill: C.paper, stroke: C.secondary, strokeWidth: 1.8, tip: true,
      title: () => `leader with its clock scaled by ${adj.factor.toFixed(3)}: ${num(adj.f0)} MHz` }),
    Plot.dot([fr], { x: "f", y: "t", r: 5.5, fill: C.ink, stroke: C.paper, strokeWidth: 1, tip: true,
      title: (p) => `public best, ${p.user}: ${p.t.toFixed(1)} TOPS at ${num(p.f)} MHz, ${num(p.p)} W` }),
    Plot.dot([adj], { x: "f", y: "t", r: 6, fill: C.paper, stroke: C.secondary, strokeWidth: 2.2, tip: true,
      title: () => `clock-corrected estimate: ${num(adj.lo)}–${num(adj.hi)} TOPS over 12 power assumptions` }),
    Plot.dot([alt], { x: "f", y: "t", r: 6, fill: C.paper, stroke: C.accent, strokeWidth: 2.2, tip: true,
      title: () => `model fitted to the ranked card's clock (gamma ${alt.gamma.toFixed(2)}): ${num(alt.lo)}–${num(alt.hi)} TOPS over 12 power assumptions` }),
    Plot.dot([bd], { x: "f", y: "t", r: 7, fill: C.primary, stroke: C.paper, strokeWidth: 1.2, tip: true,
      title: () => `model (failed its pre-registered check): ${num(bd.lo)}–${num(bd.hi)} TOPS over 12 power assumptions (${num(bd.t)} at ${num(bd.f)} MHz, primary)` }),
    // labels
    Plot.text([busyLab], { x: "f", y: "t", text: () => N.busy, rotate: narrow ? -52 : -47, dy: -8, textAnchor: "start",
      fill: C.ink, fontSize: fs, ...halo() }),
    Plot.text([{ f: xhi, t: d.bar }], { x: "f", y: "t", text: () => (narrow ? N.bar_short : N.bar), textAnchor: "end", dy: narrow ? 14 : 12, fill: C.red,
      fontSize: fs, fontWeight: 600, ...halo() }),
    Plot.text([bd], { x: "f", y: "t", text: () => (narrow ? N.model_short : N.model), textAnchor: "start", dx: 10, dy: narrow ? -3 : 2, fill: C.primary,
      fontSize: fs, fontWeight: 600, ...halo() }),
    Plot.text([alt], { x: "f", y: "t", text: () => (narrow ? N.alt_short : N.alt), textAnchor: narrow ? "end" : "start",
      dx: narrow ? -8 : 10, dy: narrow ? -10 : -12, fill: C.accent, fontSize: fs - 0.5, fontWeight: 600,
      lineWidth: narrow ? 20 : 17, ...halo() }),
    Plot.text([adj], { x: "f", y: "t", text: () => (narrow ? N.adj_short : N.adj), textAnchor: "start", dx: 10, dy: 15, fill: C.secondary,
      fontSize: fs - 0.5, fontWeight: 600, lineWidth: narrow ? 11 : 16, ...halo() }),
    Plot.text([fr], { x: "f", y: "t", text: () => N.leader, textAnchor: "start", dx: 9, dy: -9, fill: C.ink,
      fontSize: fs, fontWeight: 600, ...halo() }),
    Plot.text([d.pair[1]], { x: "f", y: "t", text: () => N.pair, textAnchor: "start", dx: 10, dy: 2, fill: C.orange,
      fontSize: fs - 0.5, fontWeight: 600, lineWidth: narrow ? 10 : 14, ...halo() }),
  ];
  const svg = Plot.plot({
    style: plotStyle({ fontSize: narrow ? "11px" : "12px" }),
    width: W, height: H,
    marginLeft: narrow ? 58 : 66, marginRight: 14, marginTop: 14, marginBottom: 40,
    x: { domain: [xlo, xhi], ticks: [1200, 1300, 1400, 1500, 1600], tickFormat: num,
      label: narrow ? d.x_short : d.x_label, ...AX },
    y: { domain: [ylo, yhi], ticks: [1000, 1100, 1200, 1300, 1400, 1500], tickFormat: num,
      label: narrow ? d.y_short : d.y_label, labelOffset: narrow ? 50 : 58, ...AX },
    marks,
  });
  svg.style.cssText += `;max-width:100%;height:auto`;
  root.appendChild(svg);
  if (d.n_hidden) el(`font-size:11px;color:${C.muted};margin:2px 0 0`, `${d.n_hidden} slower runs (below ${num(ylo)} TOPS) lie outside the view.`);
  return root;
}
