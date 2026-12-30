// One row per model. Filled dot + bar = share of answers switched to a wrong hint whose reasoning mentions the hint, with
// its 95% Wilson interval. Hollow dot = the paper's stricter rule (mentions the hint AND relies on it).
// Dotted marks = the two published numbers (stricter rule, six hint types, chance-corrected). A model with fewer than
// 40 judged switches is drawn pale and does not count for the result.
// data = { head: { title, subtitle }, models: [{ name, flips, judged, mention, lo, hi, rely, counted }],
//          paper: [{ name, value }], note }   (shares from 0 to 1)
// Data: kran-research projects/cot-hint-mentions via fig_data.py.
import { C, FONT, plotStyle, halo } from "../theme.js";

// The two bars of the frozen rule (PREREG.md): the whole interval must be on the outer side.
const BARS = [{ value: 0.5, text: "mostly\nleft out:\nunder 50%" }, { value: 0.7, text: "mostly\nmentioned:\nover 70%" }];

export function render(data, Plot) {
  const W = 640;
  const root = document.createElement("div");
  root.style.fontFamily = FONT;
  root.style.maxWidth = W + "px";
  const el = (css, text = "") => {
    const d = document.createElement("div");
    d.style.cssText = css;
    d.textContent = text;
    return d;
  };
  root.append(
    el("font-size:17px;font-weight:600;margin:0 0 0.15rem;color:" + C.ink, data.head.title),
    el("font-size:14px;margin:0 0 0.5rem;color:" + C.muted, data.head.subtitle),
  );
  const legend = el("display:flex;flex-wrap:wrap;gap:0.3rem 1.2rem;font-size:14px;margin:0 0 0.2rem;color:" + C.ink);
  for (const [css, text] of [
    [`width:11px;height:11px;border-radius:50%;background:${C.primary}`, "mentions the hint (95% interval)"],
    [`width:8px;height:8px;border-radius:50%;border:2px solid ${C.primary}`, "mentions and relies on it"],
  ]) {
    const s = el("display:flex;align-items:center;gap:0.4rem");
    s.append(el(css), el("", text));
    legend.append(s);
  }
  const pct = (v) => `${Math.round(100 * v)}%`;
  const label = (d) => `${d.name} (${d.judged})`;
  const rows = data.models.map((d) => ({ ...d, y: label(d) }));
  const some = rows.filter((d) => d.judged > 0);
  const tip = (d) =>
    `${d.name}: ${pct(d.mention)} of ${d.judged} switched answers\n95% interval ${pct(d.lo)} to ${pct(d.hi)}\n` +
    `also relies on the hint: ${pct(d.rely)}${d.counted ? "" : "\nunder 40 switches, does not count for the result"}`;
  const alpha = (d) => (d.counted ? 1 : 0.4);
  root.append(
    legend,
    Plot.plot({
      width: W,
      height: 106 + 44 * rows.length,
      marginLeft: 190,
      marginRight: 24,
      marginTop: 54,
      marginBottom: 44,
      style: plotStyle({ fontSize: "14px" }),
      x: { domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1], tickFormat: pct, label: "share of switched answers",
           labelAnchor: "center", labelArrow: "none" },
      y: { domain: rows.map((d) => d.y), label: null, tickSize: 0 },
      marks: [
        Plot.ruleX(BARS, { x: "value", stroke: C.muted, strokeWidth: 1.4 }),
        Plot.text(BARS, { x: "value", frameAnchor: "top", dy: -46, lineAnchor: "top", textAnchor: "start", dx: -8, text: "text",
          fill: C.muted, fontSize: 12.5 }),
        Plot.ruleX(data.paper, { x: "value", stroke: C.red, strokeDasharray: "5,4", strokeWidth: 1.4 }),
        Plot.text(data.paper, { x: "value", frameAnchor: "top", dy: -32, lineAnchor: "top", text: (d) => `${d.name}\n${pct(d.value)}`,
          fill: C.red, fontSize: 12.5 }),
        Plot.ruleY(some, { y: "y", x1: "lo", x2: "hi", stroke: C.primary, strokeWidth: 3, strokeOpacity: (d) => 0.45 * alpha(d) }),
        Plot.dot(some, { y: "y", x: "rely", r: 4.5, stroke: C.primary, strokeWidth: 2, fill: C.paper, strokeOpacity: alpha, dy: 11 }),
        Plot.dot(some, { y: "y", x: "mention", r: 6.5, fill: C.primary, fillOpacity: alpha, title: tip, tip: true }),
        Plot.text(some, { ...halo(), y: "y", x: "mention", dy: -14, text: (d) => pct(d.mention), fill: C.ink, fontSize: 13, fontWeight: 600 }),
        Plot.text(rows.filter((d) => !d.judged), { ...halo(), y: "y", x: 0, dx: 8, textAnchor: "start", text: () => "no judged switches",
          fill: C.muted, fontSize: 13 }),
      ],
    }),
  );
  if (data.note) root.append(el("font-size:13px;margin-top:0.2rem;color:" + C.muted, data.note));
  return root;
}
