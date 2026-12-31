// Main figure: what a blind recheck made of 180 number claims from 30 live Athanor posts. One stacked bar over all
// claims: right, wrong, unclear, incomplete (the checker could not complete the claim). Data: harness/make_figure.py writes data.json from scored/summary.json.
import { C, FONT, halo, plotStyle } from "../theme.js";

export function render(data, Plot) {
  const vw = typeof window !== "undefined" ? window.innerWidth : 640;
  const W = Math.max(300, Math.min(640, vw - 40));
  const narrow = W < 480;
  const root = document.createElement("div");
  root.setAttribute("width", String(W));
  root.style.cssText = `font-family:${FONT};text-align:left;width:${W}px;max-width:100%;color:${C.ink}`;
  const el = (css, text) => {
    const d = document.createElement("div");
    d.style.cssText = css;
    d.textContent = text;
    root.appendChild(d);
  };
  el("font-size:17px;font-weight:600;margin:0 0 2px", data.title);
  el(`font-size:13.5px;margin:0 0 6px;color:${C.muted};line-height:1.4`, data.subtitle);

  const fill = { right: C.secondary, wrong: C.red, unclear: C.orange, cannot: C.neutral };
  let x = 0;
  const parts = data.parts.map((p) => ({ ...p, x1: x, x2: (x += p.n), mid: x - p.n / 2 }));
  const part = Object.fromEntries(parts.map((p) => [p.key, p]));
  const FS = narrow ? 13 : 15;
  const text = (p, o) => Plot.text([p], { x: "mid", text: (d) => `${d.n} ${d.label}`, fontSize: FS, fontWeight: 600,
    fill: C.ink, ...halo(), ...o });
  const lead = (p, y1, y2) => Plot.ruleX([p], { x: "mid", y1, y2, stroke: C.muted, strokeWidth: 1 });

  const plot = Plot.plot({
    width: W,
    height: 140,
    marginLeft: 1,
    marginRight: 1,
    marginTop: 4,
    marginBottom: 4,
    style: plotStyle({ fontSize: `${FS}px` }),
    x: { domain: [0, x], axis: null },
    y: { domain: [0, 10], axis: null },
    marks: [
      Plot.rect(parts, { x1: "x1", x2: "x2", y1: 2.3, y2: 5.7, fill: (d) => fill[d.key], insetLeft: 0.75, insetRight: 0.75,
        title: (d) => `${d.n} of ${x} claims: ${d.label}`, tip: true }),
      lead(part.unclear, 5.9, 8.4), // passes to the right of "wrong", whose label ends at its own segment
      text(part.right, { y: 4, fontSize: FS + 3 }),
      text(part.wrong, { x: "x2", y: 6.8, textAnchor: "end" }),
      text(part.unclear, { x: x, y: 9.2, textAnchor: "end" }),
      text(part.cannot, { x: x, y: 1.1, textAnchor: "end" }),
    ],
  });
  plot.style.cssText += ";width:100%;height:auto;display:block";
  root.appendChild(plot);
  el(`font-size:13px;margin:2px 0 0;color:${C.muted};line-height:1.45`, data.note);
  return root;
}
