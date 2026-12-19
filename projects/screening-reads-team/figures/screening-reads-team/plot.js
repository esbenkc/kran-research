// One frozen screening prompt, the same startups, two views of each startup's packet.
// Two panels: all labelled startups, and the clear decisions only (invested or passed). Two rows per panel:
// "with team chat" (the full packet, rebuilt at the time of the first machine decision) and
// "pitch alone" (only what the founder sent). Dot = AUC against the team's later go/no decision,
// line = 95% bootstrap interval over startups. Solid vertical rule = chance (0.5),
// dashed vertical rule = the frozen bar for a "useful ranking" (0.70).
// The numbers sit in the left column under each row name, so no label crosses a rule.
// data = {
//   title, subtitle, answer, xLabel, note, source,
//   chance: number, chanceLabel, bar: number, barLabel, keyLine,
//   views:  [{ id, label }],                       // row order; first = with chat, second = pitch alone
//   panels: [{ id, label }],                       // top to bottom
//   rows:   [{ panel, view, label, auc, lo, hi }]  // all in [0, 1]
// }
// Data: kran-research projects/screening-reads-team/run.py writes data.json from results/numbers.json.
import { C, FONT, plotStyle } from "../theme.js";

const f2 = (v) => v.toFixed(2); // axis ticks and the two reference lines
const f3 = (v) => v.toFixed(3); // results, as the post prints them

export function render(data, Plot) {
  const vw = typeof window !== "undefined" ? window.innerWidth : 640;
  const W = Math.max(320, Math.min(640, vw - 40));
  const narrow = W < 460;
  const root = document.createElement("div");
  root.setAttribute("width", W);
  root.style.cssText = `font-family:${FONT};text-align:left;max-width:${W}px;color:${C.ink}`;
  const el = (css, text, parent = root) => {
    const d = document.createElement("div");
    d.style.cssText = css;
    if (text) d.textContent = text;
    parent.appendChild(d);
    return d;
  };
  const first = data.views[0].id;
  const hue = (r) => (r.view === first ? C.secondary : C.primary);

  el("font-size:17px;font-weight:600;margin:0 0 2px", data.title);
  if (data.subtitle) el(`font-size:13.5px;margin:0 0 6px;color:${C.muted}`, data.subtitle);

  const key = el("display:flex;flex-wrap:wrap;gap:2px 14px;margin:0 0 4px;font-size:12.5px", "");
  const dot = (c) => `<svg width="14" height="14" style="flex:none"><circle cx="7" cy="7" r="5" fill="${c}"/></svg>`;
  const lineSvg = `<svg width="22" height="14" style="flex:none"><line x1="1" y1="7" x2="21" y2="7" stroke="${C.ink}" stroke-width="1.6"/></svg>`;
  const rule = (dash) =>
    `<svg width="12" height="14" style="flex:none"><line x1="6" y1="1" x2="6" y2="13" stroke="${C.ink}" stroke-width="1.4" ${dash ? 'stroke-dasharray="3,2"' : ""}/></svg>`;
  key.innerHTML = [
    [dot(C.secondary), data.views[0].label],
    [dot(C.primary), data.views[1].label],
    [lineSvg, data.keyLine],
    [rule(false), `${data.chanceLabel} (${f2(data.chance)})`],
    [rule(true), data.barLabel],
  ]
    .map(([s, t]) => `<span style="display:inline-flex;align-items:center;gap:5px">${s}${t}</span>`)
    .join("");
  if (data.answer) el("font-size:13px;font-weight:600;margin:4px 0 2px", data.answer);

  const ML = narrow ? 134 : 156;
  const MR = narrow ? 14 : 24;
  const FS = narrow ? "11px" : "12.5px";
  const tFS = narrow ? 10.5 : 11.5;
  const RH = 46;
  const lo = Math.min(0.25, Math.floor(Math.min(...data.rows.map((r) => r.lo)) * 20) / 20);
  const tip = (r) =>
    `${r.panelLabel}\n${r.label}: AUC ${f3(r.auc)} (95% interval ${f3(r.lo)} to ${f3(r.hi)})`;

  data.panels.forEach((p, i) => {
    const live = data.rows.filter((r) => r.panel === p.id).map((r) => ({ ...r, panelLabel: p.label, txt: `${f3(r.auc)} (${f3(r.lo)} to ${f3(r.hi)})` }));
    const last = i === data.panels.length - 1;
    const box = el("", "");
    el(`font-size:13px;font-weight:600;margin:${i ? 10 : 4}px 0 0`, p.label, box);
    const left = { x: () => lo, y: "label", textAnchor: "end", dx: -10 };
    const svg = Plot.plot({
      width: W,
      height: live.length * RH + (last ? 46 : 8),
      marginLeft: ML,
      marginRight: MR,
      marginTop: 4,
      marginBottom: last ? 42 : 4,
      style: plotStyle({ fontSize: FS }),
      x: {
        domain: [lo, 1],
        ticks: [0.25, 0.5, 0.75, 1].filter((t) => t >= lo),
        tickFormat: f2,
        axis: last ? "bottom" : null,
        label: last ? data.xLabel : null,
        labelAnchor: "center",
        labelArrow: "none",
        labelOffset: 36,
      },
      y: { domain: live.map((r) => r.label), axis: null, padding: 0.3 },
      marks: [
        Plot.gridX([0.25, 0.75, 1].filter((t) => t >= lo), { stroke: C.grid, strokeOpacity: 1 }),
        Plot.ruleX([data.chance], { stroke: C.ink, strokeWidth: 1.4 }),
        Plot.ruleX([data.bar], { stroke: C.ink, strokeWidth: 1.4, strokeDasharray: "3,2" }),
        Plot.ruleY(live, { y: "label", x1: "lo", x2: "hi", stroke: hue, strokeWidth: 2.2 }),
        Plot.dot(live, { y: "label", x: "auc", r: 6, fill: hue, stroke: C.paper, strokeWidth: 1.5, tip: true, title: tip }),
        Plot.text(live, { ...left, text: "label", dy: -8, fontWeight: 600, fill: C.ink }),
        Plot.text(live, { ...left, text: "txt", dy: 8, fontSize: tFS, fill: C.muted }),
      ],
    });
    svg.style.cssText += ";width:100%;height:auto;display:block";
    box.appendChild(svg);
  });
  if (data.note) el(`font-size:12px;color:${C.muted};margin:6px 0 0`, data.note);
  if (data.source) el(`font-size:12px;color:${C.muted};margin:2px 0 0`, data.source);
  return root;
}
