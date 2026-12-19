/* Results explorer: model picker, tabbed views, recommender. Data: /api/results (live) or results.json (snapshot). */
"use strict";
{
  const { css, el, esc, f, ticks, showTip, hideTip, legendHtml, tween, LineChart, MC, ML, ORDER, ease } = window.ECG;
  const $ = (id) => document.getElementById(id);
  const CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"];
  const CN = { NORM: "Normal", MI: "Myocardial infarction", STTC: "ST/T change", CD: "Conduction disturbance", HYP: "Hypertrophy", macro: "All classes", joint: "All five at once" };
  const LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"];
  const lc = (row, l) => row[l] ?? row[l.replace("AV", "aV")];
  const LL = (l) => l.replace("AV", "aV");
  const GROUPS = [["sex:0", "Male"], ["sex:1", "Female"], ["age_bin:<40", "Age < 40"], ["age_bin:40-59", "Age 40–59"], ["age_bin:60-74", "Age 60–74"], ["age_bin:>=75", "Age ≥ 75"]];
  const pct = (v, d = 1) => (v == null ? "–" : `${(100 * v).toFixed(d)}%`);

  const GLOSS = {
    auroc: "Area under the ROC curve. Probability that a patient with the condition gets a higher score than one without. 0.5 = chance, 1 = perfect.",
    auprc: "Area under the precision-recall curve. Emphasises how well positive cases are found; lower for rare conditions.",
    ece: "Expected calibration error: average gap between predicted probability and observed frequency. 0 = perfectly calibrated.",
    ts: "Temperature scaling: divides each model output by one fitted constant per class, learned on a separate calibration fold. Does not change ranking.",
    coverage: "Share of answers that include the true label. The method targets 90%.",
    dcov: "Coverage counted only among patients who truly have the condition: how often the disease is not ruled out.",
    unsure: "Share of answers where the model says 'unsure' (both present and absent kept). Lower is more decisive.",
    snr: "Signal-to-noise ratio in decibels. 20 dB is mild, 0 dB means the noise is as strong as the ECG itself.",
    trust: "Signal-quality index computed from the ECG alone, quality-specific conformal thresholds, and a re-record request when a lead is flat.",
    ig: "Integrated Gradients: attributes the model's score to each input sample by integrating gradients from a flat-line baseline. Contributions add up to the score.",
    shap: "TreeSHAP: exact Shapley values for tree models; feature contributions add up to the score.",
  };

  /* ---------- generic dot-and-whisker (rows × models), values glide between updates ---------- */
  class DotWhisker {
    constructor(node, o = {}) {
      this.node = node; this.o = o; this.cur = {}; this.dom = null;
      this.leg = document.createElement("div"); this.leg.className = "legend"; node.appendChild(this.leg);
      this.svg = el("svg", {}, node);
      new ResizeObserver(() => this.draw()).observe(node);
    }
    update(rows, series, opt = {}) {
      this.rows = rows; this.series = series; this.opt = opt;
      this.leg.innerHTML = legendHtml(series.map((s) => ({ name: s.name, color: s.color, dot: true })));
      const tgt = {};
      for (const r of rows) for (const s of series) { const v = s.get(r.key); if (v && v[0] != null) tgt[`${r.key}|${s.id}`] = v; }
      const vals = Object.values(tgt).flatMap((v) => [v[1] ?? v[0], v[2] ?? v[0]]).concat(opt.ref != null ? [opt.ref] : []);
      let tdom = vals.length ? [Math.min(...vals), Math.max(...vals)] : [0, 1];
      const pad = (tdom[1] - tdom[0]) * 0.08 || 0.01; tdom = [tdom[0] - pad, tdom[1] + pad];
      if (opt.domain) tdom = opt.domain;
      const from = { ...this.cur }, fdom = this.dom || tdom, t0 = performance.now(), tok = (this.anim = {});
      this.target = tgt;
      const step = (now) => {
        if (this.anim !== tok) return;
        const k = ease(Math.min(1, (now - t0) / 550));
        this.cur = {};
        for (const key in tgt) { const a = from[key] || tgt[key]; this.cur[key] = tgt[key].map((v, i) => (v == null ? null : (a[i] ?? v) + (v - (a[i] ?? v)) * k)); }
        this.dom = fdom.map((v, i) => v + (tdom[i] - v) * k);
        this.draw();
        if (k < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }
    draw() {
      if (!this.rows || !this.dom) return;
      const W = this.node.clientWidth, H = Math.max(140, this.node.clientHeight - this.leg.offsetHeight - 4), svg = this.svg, o = this.opt;
      if (W < 60) return;                                   // hidden view
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H); svg.textContent = "";
      const lw = this.o.labelW || 96, m = { l: lw, r: 14, t: o.refLabel ? 20 : 6, b: 24 }, [x0, x1] = this.dom, band = (H - m.t - m.b) / this.rows.length;
      const X = (z) => m.l + ((z - x0) / (x1 - x0 || 1)) * (W - m.l - m.r);
      const fmt = this.o.fmt || ((v) => f(v));
      for (const t of ticks(x0, x1, Math.max(3, Math.floor(W / 85)))) {
        if (t < x0 || t > x1) continue;
        el("line", { x1: X(t), x2: X(t), y1: m.t, y2: H - m.b, class: "gl" }, svg);
        el("text", { x: X(t), y: H - m.b + 15, "text-anchor": "middle" }, svg).textContent = this.o.tick ? this.o.tick(t) : fmt(t);
      }
      if (o.ref != null) {
        el("line", { x1: X(o.ref), x2: X(o.ref), y1: m.t, y2: H - m.b, stroke: css("--text-2"), "stroke-dasharray": "5 4", opacity: 0.8 }, svg);
        if (o.refLabel) el("text", { x: X(o.ref), y: m.t - 8, "text-anchor": "middle", style: "fill:var(--text-2)" }, svg).textContent = o.refLabel;
      }
      const n = this.series.length;
      this.rows.forEach((r, i) => {
        const cy = m.t + band * (i + 0.5);
        if (i % 2 === 1) el("rect", { x: 0, y: m.t + band * i, width: W, height: band, fill: css("--surface-2"), opacity: 0.45 }, svg);
        el("text", { x: m.l - 12, y: cy + 4, "text-anchor": "end", style: `fill:${r.bold ? "var(--text)" : "var(--text-2)"};font-weight:${r.bold ? 600 : 500};font-size:11.5px` }, svg).textContent = r.label;
        this.series.forEach((s, j) => {
          const a = this.cur[`${r.key}|${s.id}`], tg = this.target[`${r.key}|${s.id}`];
          if (!a) return;
          const off = (j - (n - 1) / 2) * Math.min(10, band / (n + 1));
          if (a[1] != null) el("line", { x1: X(a[1]), x2: X(a[2]), y1: cy + off, y2: cy + off, stroke: s.color, "stroke-width": 2, "stroke-linecap": "round", opacity: 0.75 }, svg);
          const dot = el("circle", { cx: X(a[0]), cy: cy + off, r: 4.5, fill: s.color, stroke: css("--surface"), "stroke-width": 2 }, svg);
          const hit = el("rect", { x: Math.min(X(a[1] ?? a[0]), X(a[0])) - 8, y: cy + off - 6, width: Math.abs(X(a[2] ?? a[0]) - X(a[1] ?? a[0])) + 16, height: 12, fill: "transparent" }, svg);
          hit.addEventListener("mousemove", (e) => {
            dot.setAttribute("r", 6.5);
            const extra = s.extra ? s.extra(r.key) : "";
            showTip(`<div class="t">${esc(r.tipLabel || r.label)}</div><div class="r"><span><i style="background:${s.color}"></i>${esc(s.name)}</span><b>${fmt(tg[0])}</b></div>${tg[1] != null ? `<div class="t" style="margin:4px 0 0">95% CI ${fmt(tg[1])} – ${fmt(tg[2])}</div>` : ""}${extra}`, e.clientX, e.clientY);
          });
          hit.addEventListener("mouseleave", () => { dot.setAttribute("r", 4.5); hideTip(); });
        });
      });
      if (!Object.keys(this.cur).length) el("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "empty" }, svg).textContent = o.empty || "No data for this selection";
    }
  }

  /* ---------- state ---------- */
  let D = null;
  const saved = JSON.parse(localStorage.getItem("ecg.models") || "null");
  let SEL = new Set(saved && saved.length ? saved : ORDER);
  const models = () => ORDER.filter((m) => SEL.has(m) && D?.accuracy[m]);
  const ser = (get, extra) => models().map((m) => ({ id: m, name: ML[m], color: MC[m], get: (k) => get(m, k), extra: extra ? (k) => extra(m, k) : null }));
  const opts = (node, items, val) => { node.innerHTML = items.map(([v, l]) => `<option value="${esc(v)}"${v === val ? " selected" : ""}>${esc(l)}</option>`).join(""); };

  function chips() {
    $("chips").innerHTML = ORDER.filter((m) => !D || D.accuracy[m]).map((m) =>
      `<button class="chip${SEL.has(m) ? " on" : ""}" data-m="${m}" aria-pressed="${SEL.has(m)}"><i style="background:${MC[m]}"></i>${esc(ML[m])}</button>`).join("");
  }
  $("chips").addEventListener("click", (e) => {
    const b = e.target.closest(".chip"); if (!b) return;
    const m = b.dataset.m;
    if (SEL.has(m) && SEL.size === 1) return;               // keep at least one model
    SEL.has(m) ? SEL.delete(m) : SEL.add(m);
    localStorage.setItem("ecg.models", JSON.stringify([...SEL]));
    chips(); renderAll();
  });

  /* ---------- glossary tooltips ---------- */
  document.addEventListener("mouseover", (e) => {
    const t = e.target.closest("[data-g]");
    if (t && GLOSS[t.dataset.g]) { const r = t.getBoundingClientRect(); showTip(`<div class="gl-tip">${esc(GLOSS[t.dataset.g])}</div>`, r.left, r.top); }
  });
  document.addEventListener("mouseout", (e) => { if (e.target.closest("[data-g]")) hideTip(); });

  /* ---------- tabs ---------- */
  const VIEWS = ["overview", "accuracy", "calibration", "uncertainty", "robustness", "explain", "training"];
  function route() {
    const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
    for (const id of VIEWS) { const s = $(`v-${id}`); const on = id === v; if (on && s.hidden) { s.hidden = false; s.classList.remove("enter"); void s.offsetWidth; s.classList.add("enter"); } else if (!on) s.hidden = true; }
    document.querySelectorAll("#tabs a").forEach((a) => a.classList.toggle("on", a.getAttribute("href") === `#${v}`));
    document.body.dataset.view = v;
    if (D) renderAll();
  }
  addEventListener("hashchange", route);

  /* ---------- overview ---------- */
  const ageKeys = GROUPS.filter((g) => g[0].startsWith("age")).map((g) => g[0]);
  const COLS = [
    { id: "auroc", label: "Macro AUROC", g: "auroc", hi: true, get: (m) => D.accuracy[m]?.auroc_macro },
    { id: "auprc", label: "Macro AUPRC", g: "auprc", hi: true, get: (m) => D.accuracy[m]?.auprc_macro },
    { id: "ece", label: "Calibration error", g: "ece", hi: false, get: (m) => D.calibration.metrics[m]?.ts?.ece_macro },
    { id: "worst", label: "Worst age-group coverage", g: "coverage", hi: true, pct: true, get: (m) => {
      const g = D.conformal.groups[m]?.label_cond; if (!g) return null;
      return ageKeys.map((k) => g[k]?.macro?.coverage).filter(Boolean).reduce((a, b) => (!a || b[0] < a[0] ? b : a), null);
    } },
    { id: "unsure", label: "Unsure rate", g: "unsure", hi: false, pct: true, get: (m) => D.conformal.summary[m]?.label_cond?.macro?.ambiguous },
    { id: "noise", label: "AUROC under heavy noise", g: "snr", hi: true, get: (m) => D.robustness.corruption[m]?.noise_snr0?.auroc_macro },
    { id: "trust", label: "Disease caught, heavy noise + trust layer", g: "trust", hi: true, pct: true, get: (m) => D.robustness.trust[m]?.["qa+guard"]?.noise_snr0?.disease_coverage },
  ];
  const GOALS = [
    ["auroc", "Overall diagnostic accuracy", "Ranks patients with each condition above those without, averaged over the five diagnoses."],
    ["ece", "Probabilities you can take at face value", "Smallest gap between the stated probability and how often the diagnosis is actually present, after temperature scaling."],
    ["worst", "Consistent reliability across age groups", "Highest coverage in its worst-served age group, using per-diagnosis thresholds (target 90%)."],
    ["unsure", "Fewest 'unsure' answers", "Most decisive while keeping the 90% guarantee: fewer cases need a human second look."],
    ["trust", "Noisy or low-quality recordings", "Most diseases still caught at 0 dB noise when the signal-quality trust layer is on."],
  ];
  const cfmt = (c, v) => (c.pct ? pct(v) : f(v));

  function renderOverview() {
    const ms = models();
    const goal = $("o-goal").value || "auroc", col = COLS.find((c) => c.id === goal), G = GOALS.find((g) => g[0] === goal);
    const ranked = ms.map((m) => ({ m, v: col.get(m) })).filter((r) => r.v).sort((a, b) => (col.hi ? b.v[0] - a.v[0] : a.v[0] - b.v[0]));
    const best = ranked[0], ru = ranked[1];
    let tie = "";
    if (best && ru) {
      const overlap = best.v[1] <= ru.v[2] && ru.v[1] <= best.v[2];
      tie = overlap ? `Confidence intervals overlap with ${esc(ML[ru.m])} (${cfmt(col, ru.v[0])}): treat as close.` : `Clearly ahead of ${esc(ML[ru.m])} (${cfmt(col, ru.v[0])}); intervals do not overlap.`;
    }
    let trade = "";
    if (best && ms.length > 2) {
      const worst = COLS.filter((c) => c.id !== goal).filter((c) => {
        const r = ms.map((m) => ({ m, v: c.get(m) })).filter((x) => x.v).sort((a, b) => (c.hi ? a.v[0] - b.v[0] : b.v[0] - a.v[0]));
        return r[0]?.m === best.m;
      });
      trade = worst.length ? `Trade-off: weakest of the selected models on ${worst.map((c) => c.label.toLowerCase()).join(", ")}.` : "No trade-off: it is never last on any other measure.";
    }
    $("o-reco").innerHTML = best ? `
      <div class="reco-main"><span class="eyebrow">Recommended</span>
        <div class="reco-name"><i style="background:${MC[best.m]}"></i>${esc(ML[best.m])}</div>
        <p>${esc(G[2])}</p></div>
      <div class="reco-val"><span class="eyebrow">${esc(col.label)}</span><div class="big" id="o-big"></div><span class="ci">95% CI ${cfmt(col, best.v[1])} – ${cfmt(col, best.v[2])}</span></div>
      <div class="reco-notes">${tie ? `<p>${tie}</p>` : ""}${trade ? `<p>${esc(trade)}</p>` : ""}</div>` : `<p class="empty">No results for the selected models.</p>`;
    $("o-reco").classList.remove("pop"); void $("o-reco").offsetWidth; $("o-reco").classList.add("pop");
    if (best) tween("o-big", best.v[0], (v) => cfmt(col, v), 700);

    const bestOf = {};
    for (const c of COLS) {
      const r = ms.map((m) => ({ m, v: c.get(m) })).filter((x) => x.v);
      if (r.length) bestOf[c.id] = r.reduce((a, b) => ((c.hi ? b.v[0] > a.v[0] : b.v[0] < a.v[0]) ? b : a)).m;
    }
    $("o-score").innerHTML = `<thead><tr><th>Model</th>${COLS.map((c) => `<th class="num${c.id === goal ? " pick" : ""}"><span data-g="${c.g}">${esc(c.label)}</span><small>${c.hi ? "higher is better" : "lower is better"}</small></th>`).join("")}</tr></thead><tbody>${
      ms.map((m) => `<tr><td><span class="mdl"><i style="background:${MC[m]}"></i>${esc(ML[m])}</span></td>${COLS.map((c) => {
        const v = c.get(m);
        return `<td class="num${bestOf[c.id] === m ? " best" : ""}${c.id === goal ? " pick" : ""}">${v ? `${cfmt(c, v[0])}<span class="ci">${cfmt(c, v[1])}–${cfmt(c, v[2])}</span>` : "–"}</td>`;
      }).join("")}</tr>`).join("")}</tbody>`;
  }

  /* ---------- accuracy ---------- */
  const aChart = new DotWhisker($("a-chart"), { labelW: 150 });
  function renderAccuracy() {
    const met = $("a-metric").value;
    const rows = [...CLASSES.map((c) => ({ key: c, label: `${CN[c]}`, tipLabel: `${CN[c]} (${c}) · ${met.toUpperCase()}` })), { key: "macro", label: "Average (macro)", bold: true, tipLabel: `Macro ${met.toUpperCase()}` }];
    aChart.update(rows, ser((m, k) => D.accuracy[m]?.[`${met}_${k}`]));
    const ms = models();
    const a = $("a-ma"), b = $("a-mb");
    const pa = ms.includes(a.value) ? a.value : ms[0], pb = ms.includes(b.value) && b.value !== pa ? b.value : ms.find((m) => m !== pa);
    opts(a, ms.map((m) => [m, ML[m]]), pa); opts(b, ms.map((m) => [m, ML[m]]), pb);
    if (!pb) { $("a-delta").innerHTML = `<p class="empty">Select at least two models to compare.</p>`; return; }
    const rowsD = [...CLASSES, "macro"].map((k) => {
      let d = D.deltas.find((x) => x.metric === `auroc_${k}` && x.a === pa && x.b === pb), sign = 1;
      if (!d) { d = D.deltas.find((x) => x.metric === `auroc_${k}` && x.a === pb && x.b === pa); sign = -1; }
      return { k, d, sign };
    });
    if (!rowsD.some((r) => r.d)) { $("a-delta").innerHTML = `<p class="empty">This pair was not compared in the study.</p>`; return; }
    const span = Math.max(0.02, ...rowsD.filter((r) => r.d).flatMap((r) => [Math.abs(r.d.v[1]), Math.abs(r.d.v[2])]));
    const P = (v) => `${50 + (50 * v) / span}%`;
    $("a-delta").innerHTML = `<div class="dl hdr"><span>AUROC difference</span><span class="axis"><span>${esc(ML[pb])} better</span><span>${esc(ML[pa])} better</span></span><span class="num">Δ</span><span class="num">p</span></div>` + rowsD.map(({ k, d, sign }) => {
      if (!d) return "";
      const [v, lo, hi] = sign > 0 ? d.v : [-d.v[0], -d.v[2], -d.v[1]];
      const sig = d.p < 0.05, col = v >= 0 ? MC[pa] : MC[pb];
      return `<div class="dl"><span class="${k === "macro" ? "b" : ""}">${k === "macro" ? "Average" : CN[k]}</span><span class="track"><span class="zero"></span><span class="ci" style="left:${P(lo)};width:calc(${P(hi)} - ${P(lo)});background:${col}"></span><span class="pt" style="left:${P(v)};background:${col}"></span></span><span class="num">${Math.abs(v) < 5e-4 ? "" : v > 0 ? "+" : "−"}${f(Math.abs(v))}</span><span class="num ${sig ? "sig" : "dim"}">${d.p < 0.001 ? "<0.001" : f(d.p, 3)}</span></div>`;
    }).join("") + `<p class="note">Paired over the same test patients. p < 0.05 shown in bold; otherwise the gap may be chance.</p>`;
  }
  ["a-metric", "a-ma", "a-mb"].forEach((id) => $(id).addEventListener("change", renderAccuracy));

  /* ---------- calibration ---------- */
  const rel = new LineChart($("c-rel"), { xLabel: "predicted probability", xDigits: 2, fy: (v) => `${f(v, 2)} observed` });
  const cGrp = new DotWhisker($("c-grp"), { labelW: 92 });
  function renderCalibration() {
    const c = $("c-class").value || "NORM", st = $("c-state").value;
    const ms = models().filter((m) => D.reliability[m]?.[st]);
    rel.legend(ms.map((m) => ({ name: ML[m], color: MC[m] })));
    rel.update(ms.map((m) => ({ name: ML[m], color: MC[m], points: D.reliability[m][st][c].map((p) => [p[0], p[1]]), dots: true, width: 2 })), { xDomain: [0, 1], yDomain: [0, 1], diag: true });
    $("c-relcap").textContent = `${CN[c]} · ${st === "ts" ? "after" : "before"} temperature scaling`;
    const rows = [{ key: "all", label: "All patients", bold: true }, ...GROUPS.map(([k, l]) => ({ key: k, label: l }))];
    cGrp.update(rows, ser((m, k) => {
      if (k === "all") return D.calibration.metrics[m]?.[st]?.ece_macro;
      const [v, g] = k.split(":"); return D.calibration.groups.find((x) => x.model === m && x.state === st && x.var === v && x.group === g)?.ece;
    }, (m, k) => {
      const T = D.calibration.temperatures[m];
      return k === "all" && T ? `<div class="t" style="margin:4px 0 0">Temperatures ${T.map((t) => f(t, 2)).join(" · ")}</div>` : "";
    }));
  }
  ["c-class", "c-state"].forEach((id) => $(id).addEventListener("change", renderCalibration));

  /* ---------- uncertainty ---------- */
  const METHODS = [
    ["label_cond", "Per diagnosis status (recommended)", "Separate thresholds for patients with and without each diagnosis, so people who have the disease also get the 90% guarantee."],
    ["marginal", "Single threshold", "One threshold per diagnosis for everyone. Guarantees 90% on average, but not for any particular group."],
    ["mondrian_sex", "Per sex", "Separate thresholds for male and female patients."],
    ["mondrian_age", "Per age band", "Separate thresholds for each of four age bands."],
    ["label_age", "Per diagnosis status × age", "Thresholds per diagnosis status within each age band: the strictest guarantee, at the cost of more unsure answers."],
    ["joint", "All five diagnoses jointly", "One answer set over all five diagnoses: 90% means every one of the five answers is right at once."],
  ];
  const uGrp = new DotWhisker($("u-grp"), { labelW: 92, fmt: (v) => pct(v), tick: (t) => `${Math.round(t * 100)}%` });
  const uCls = new DotWhisker($("u-cls"), { labelW: 150, fmt: (v) => pct(v), tick: (t) => `${Math.round(t * 100)}%` });
  function renderUncertainty() {
    const meth = $("u-method").value || "label_cond";
    let c = $("u-class").value || "macro";
    const clsOpts = meth === "joint" ? [["joint", CN.joint]] : [["macro", "All classes"], ...CLASSES.map((k) => [k, CN[k]])];
    if (!clsOpts.some((o) => o[0] === c)) c = clsOpts[0][0];
    opts($("u-class"), clsOpts, c);
    const M = METHODS.find((x) => x[0] === meth);
    const tiles = models().map((m) => {
      const s = D.conformal.summary[m]?.[meth]?.[c];
      return s ? `<div class="mt"><span class="mdl"><i style="background:${MC[m]}"></i>${esc(ML[m])}</span><span><b>${pct(s.coverage?.[0])}</b> coverage</span><span><b>${pct(s.ambiguous?.[0])}</b> unsure</span></div>` : "";
    }).join("");
    $("u-desc").innerHTML = `<span>${esc(M[2])}</span><span class="mts">${tiles}</span>`;
    const rows = [{ key: "all", label: "All patients", bold: true }, ...GROUPS.map(([k, l]) => ({ key: k, label: l }))];
    uGrp.update(rows, ser((m, k) => (k === "all" ? D.conformal.summary[m]?.[meth]?.[c]?.coverage : D.conformal.groups[m]?.[meth]?.[k]?.[c]?.coverage),
      (m, k) => { const g = k === "all" ? D.conformal.summary[m]?.[meth]?.[c] : D.conformal.groups[m]?.[meth]?.[k]?.[c]; return g?.ambiguous ? `<div class="t" style="margin:4px 0 0">Unsure ${pct(g.ambiguous[0])}</div>` : ""; }),
    { ref: 0.9, refLabel: "90% target" });
    const crow = meth === "joint" ? [] : CLASSES.map((k) => ({ key: k, label: CN[k] }));
    uCls.update(crow, ser((m, k) => D.conformal.summary[m]?.[meth]?.[k]?.coverage_pos,
      (m, k) => { const s = D.conformal.summary[m]?.[meth]?.[k]; return s?.ambiguous ? `<div class="t" style="margin:4px 0 0">Unsure ${pct(s.ambiguous[0])}</div>` : ""; }),
    { ref: 0.9, refLabel: "90%", empty: "Disease coverage is per diagnosis; not defined for the joint set" });
  }
  ["u-method", "u-class"].forEach((id) => $(id).addEventListener("change", renderUncertainty));

  /* ---------- robustness ---------- */
  const KINDS = {
    noise: { set: ["clean", "noise_snr20", "noise_snr10", "noise_snr5", "noise_snr0"], lab: ["Clean", "20 dB", "10 dB", "5 dB", "0 dB"], name: "Electrical noise (SNR)" },
    wander: { set: ["clean", "wander_0.5mV", "wander_1mV"], lab: ["Clean", "0.5 mV", "1 mV"], name: "Baseline wander amplitude" },
    zero: { set: ["clean", ...LEADS.map((l) => `zero_${l}`)], lab: ["Clean", ...LEADS.map(LL)], name: "Lead set to flat" },
  };
  const RMET = [
    ["auroc", "AUROC (macro)", false], ["disease_coverage", "Disease caught", true], ["coverage", "Coverage", true],
    ["ambiguous", "Unsure rate", true], ["abstain", "Re-record requests", true],
  ];
  const rChart = new LineChart($("r-chart"), { xLabel: "", xDigits: 0, fy: (v) => f(v, 3) });
  function rGet(m, setting, met, trust) {
    if (met === "auroc") return D.robustness.corruption[m]?.[setting]?.auroc_macro;
    return D.robustness.trust[m]?.[trust ? "qa+guard" : "baseline"]?.[setting]?.[met];
  }
  function renderRobustness() {
    const kind = $("r-kind").value, met = $("r-metric").value || "disease_coverage", K = KINDS[kind];
    const guarded = $("r-trust").checked && kind === "zero" && met !== "abstain" && met !== "auroc";
    const trust = $("r-trust").checked && !guarded;
    const M = RMET.find((x) => x[0] === met), isP = M[2];
    $("r-trust").disabled = met === "auroc"; $("r-trust").parentElement.classList.toggle("off", met === "auroc");
    const ms = models(), series = [];
    for (const m of ms) {
      const pts = (t) => K.set.map((s, i) => { const v = rGet(m, s, met, t); return v ? [i, v[0], v[1], v[2]] : [i, NaN]; });
      if (met !== "auroc" && trust) {
        series.push({ name: `${ML[m]} · trust layer`, color: MC[m], points: pts(true), dots: true, width: 2.2, band: pts(true).filter((p) => p[2] != null).map((p) => [p[0], p[2], p[3]]) });
        series.push({ name: `${ML[m]} · standard`, color: MC[m], points: pts(false), width: 1.4, dash: "4 4", opacity: 0.55 });
      } else series.push({ name: ML[m], color: MC[m], points: pts(false), dots: true, width: 2.2, band: pts(false).filter((p) => p[2] != null).map((p) => [p[0], p[2], p[3]]) });
    }
    rChart.o.fy = (v) => (isP ? pct(v) : f(v, 3));
    rChart.o.yTick = isP ? (t) => `${Math.round(t * 100)}%` : null;
    rChart.o.xLabel = K.name;
    rChart.legend(met !== "auroc" && trust ? [...ms.map((m) => ({ name: ML[m], color: MC[m] })), { name: "dashed = without trust layer", color: css("--text-3") }] : ms.map((m) => ({ name: ML[m], color: MC[m] })));
    const hl = met === "coverage" || met === "disease_coverage" ? [{ y: 0.9, label: "90% target" }] : [];
    rChart.update(series, { xDomain: [-0.3, K.set.length - 0.7], xTicks: K.lab.map((l, i) => [i, l]), hlines: hl });
    $("r-title").textContent = `${M[1]} · ${K.name.charAt(0).toLowerCase()}${K.name.slice(1)}`;
    $("r-cap").textContent = met === "auroc" ? "ranking quality; trust layer does not change it" : trust ? "solid = with trust layer · whiskers 95% CI" : "whiskers 95% CI";
    $("r-guard").hidden = !guarded;
    // cards: worst setting per model
    const worstIdx = kind === "zero" ? null : K.set.length - 1;
    $("r-cards").innerHTML = ms.map((m) => {
      let idx = worstIdx;
      if (idx == null) { // lead whose loss hurts most
        let w = -Infinity; K.set.slice(1).forEach((s, i) => { const v = rGet(m, s, met, false), c0 = rGet(m, "clean", met, false); if (v && c0) { const d = (met === "ambiguous" || met === "abstain" ? 1 : -1) * (v[0] - c0[0]); if (d > w) { w = d; idx = i + 1; } } });
      }
      if (idx == null) return "";
      const c0 = rGet(m, "clean", met, false), v0 = rGet(m, K.set[idx], met, false), v1 = met !== "auroc" && $("r-trust").checked ? rGet(m, K.set[idx], met, true) : null;
      if (!c0 || !v0) return "";
      const fm = (v) => (isP ? pct(v) : f(v));
      return `<div class="rc"><div class="mdl"><i style="background:${MC[m]}"></i>${esc(ML[m])}</div><div class="rc-k">${kind === "zero" ? `Worst lead lost: ${K.lab[idx]}` : `At ${K.lab[idx]}`}</div>
        <div class="rc-v">${fm(c0[0])}<span class="arr">→</span>${fm(v0[0])}${v1 && !guarded ? `<span class="arr">→</span><b>${fm(v1[0])}</b>` : ""}</div>
        <div class="rc-n">clean → corrupted${guarded ? ` · trust layer: re-record ${pct(rGet(m, K.set[idx], "abstain", true)?.[0], 0)}` : v1 ? " → with trust layer" : ""}</div></div>`;
    }).join("");
  }
  ["r-kind", "r-metric", "r-trust"].forEach((id) => $(id).addEventListener("change", renderRobustness));

  /* ---------- explainability ---------- */
  const heatNode = $("e-heat");
  new ResizeObserver(() => D && document.body.dataset.view === "explain" && renderHeat()).observe(heatNode);
  function divColor(t) {   // t in [-1, 1]: cool (blue) ← neutral → warm (orange)
    const neg = [51, 140, 237], pos = [231, 102, 36], mid = [38, 43, 51];
    const c = t >= 0 ? pos : neg, k = Math.min(1, Math.abs(t)) ** 0.8;
    return `rgb(${mid.map((v, i) => Math.round(v + (c[i] - v) * k)).join(",")})`;
  }
  function renderHeat() {
    const cls = $("e-class").value || "HYP";
    const ms = models().filter((m) => D.explain.contrib[m]);
    if (heatNode.clientWidth < 60) return;
    const W = heatNode.clientWidth, lw = 132, cw = (W - lw - 8) / 12, ch = 38, H = ms.length * (ch + 6) + 30;
    let svg = heatNode.querySelector("svg");
    if (!svg) svg = el("svg", {}, heatNode);
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H); svg.textContent = "";
    if (!ms.length) { el("text", { x: W / 2, y: 40, "text-anchor": "middle", class: "empty" }, svg).textContent = "Explanations are available for LightGBM, xResNet1d and HuBERT-ECG probe"; return; }
    LEADS.forEach((l, j) => { el("text", { x: lw + cw * (j + 0.5), y: 14, "text-anchor": "middle", style: "fill:var(--text-2);font-weight:500" }, svg).textContent = LL(l); });
    ms.forEach((m, i) => {
      const row = D.explain.contrib[m][cls], y = 22 + i * (ch + 6);
      const mx = Math.max(1e-6, ...LEADS.map((l) => Math.abs(lc(row, l)?.[0] || 0)));
      el("circle", { cx: 6, cy: y + ch / 2, r: 4, fill: MC[m] }, svg);
      el("text", { x: 16, y: y + ch / 2 + 4, style: "fill:var(--text);font-weight:500;font-size:12px" }, svg).textContent = ML[m];
      const top = LEADS.reduce((a, l) => ((lc(row, l)?.[0] || 0) > (lc(row, a)?.[0] || 0) ? l : a), LEADS[0]);
      LEADS.forEach((l, j) => {
        const v = lc(row, l); if (!v) return;
        const r = el("rect", { x: lw + cw * j + 1, y, width: Math.max(1, cw - 2), height: ch, rx: 4, fill: divColor(v[0] / mx), class: "cell" }, svg);
        r.style.animationDelay = `${(i * 12 + j) * 12}ms`;
        if (l === top && cw > 26) el("text", { x: lw + cw * (j + 0.5), y: y + ch / 2 + 4, "text-anchor": "middle", style: "fill:#fff;font-weight:600;font-size:10.5px;pointer-events:none" }, svg).textContent = `+${f(v[0], 2)}`;
        r.addEventListener("mousemove", (e) => showTip(`<div class="t">${esc(CN[cls])} · lead ${LL(l)}</div><div class="r"><span><i style="background:${MC[m]}"></i>${esc(ML[m])}</span><b>${v[0] >= 0 ? "+" : "−"}${f(Math.abs(v[0]), 3)}</b></div><div class="t" style="margin:4px 0 0">95% CI ${f(v[1], 3)} – ${f(v[2], 3)} logit · ${v[0] >= 0 ? "supports" : "argues against"} the diagnosis</div>`, e.clientX, e.clientY));
        r.addEventListener("mouseleave", hideTip);
      });
    });
    $("e-cap").textContent = "label = strongest supporting lead";
  }
  function renderChecks() {
    const C = D.explain.checks, ms = models();
    const st = (ok, txt) => `<span class="st ${ok ? "ok" : "no"}">${ok ? "✓" : "✕"} ${txt}</span>`;
    const blocks = [];
    if (ms.includes("lgbm")) blocks.push(`<div class="ck"><div class="mdl"><i style="background:${MC.lgbm}"></i>LightGBM</div><div class="ck-r"><span>Exact attribution</span>${st(true, "TreeSHAP sums to the score")}</div></div>`);
    for (const m of ["resnet1d", "hubert"]) {
      if (!ms.includes(m)) continue;
      const del = C.deletion_spearman_signed?.[m], rnd = C.randomization_signed_lead_contributions?.[m], err = C.ig_abs_error_max?.[m], span = C.ig_span_median?.[m];
      blocks.push(`<div class="ck"><div class="mdl"><i style="background:${MC[m]}"></i>${esc(ML[m])}</div>
        <div class="ck-r"><span>Adds up to the score</span>${st(err != null && span && err / span < 0.1, `max error ${f(err, 2)} logit`)}</div>
        <div class="ck-r"><span>Flattening a high-contribution lead lowers the score</span>${st(del > 0.3, `ρ = ${f(del, 2)}${del <= 0.3 ? " · weak" : ""}`)}</div>
        ${rnd != null ? `<div class="ck-r"><span>Map changes when weights are randomised</span>${st(rnd < 0.3, `ρ with random model = ${f(rnd, 2)}`)}</div>` : ""}</div>`);
    }
    const fh = C.flat_half_share;
    $("e-checks").innerHTML = (blocks.join("") || `<p class="empty">Select LightGBM, xResNet1d or HuBERT-ECG probe.</p>`) +
      (fh && (ms.includes("hubert") || ms.includes("resnet1d")) ? `<p class="note">Share of attribution on the flattest half of the signal: ${ms.includes("resnet1d") ? `xResNet1d ${pct(fh.resnet1d, 0)}` : ""}${ms.includes("resnet1d") && ms.includes("hubert") ? " · " : ""}${ms.includes("hubert") ? `HuBERT-ECG ${pct(fh.hubert, 0)}` : ""}. Evidence read from near-flat segments is easily swamped by noise.</p>` : "");
  }
  $("e-class").addEventListener("change", () => renderHeat());

  /* ---------- wiring ---------- */
  function renderAll() {
    if (!D) return;
    const v = document.body.dataset.view;
    if (v === "overview") renderOverview();
    else if (v === "accuracy") renderAccuracy();
    else if (v === "calibration") renderCalibration();
    else if (v === "uncertainty") renderUncertainty();
    else if (v === "robustness") renderRobustness();
    else if (v === "explain") { renderHeat(); renderChecks(); }
  }
  function initControls() {
    opts($("o-goal"), GOALS.map((g) => [g[0], g[1]]), "auroc");
    opts($("c-class"), CLASSES.map((c) => [c, CN[c]]), "NORM");
    opts($("u-method"), METHODS.map((m) => [m[0], m[1]]), "label_cond");
    opts($("r-metric"), RMET.map((m) => [m[0], m[1]]), "disease_coverage");
    opts($("e-class"), CLASSES.map((c) => [c, CN[c]]), "HYP");
    $("r-trust").checked = true;
    $("o-goal").addEventListener("change", renderOverview);
  }
  (async function load() {
    initControls(); route();
    for (const url of ["/api/results", "results.json"]) {
      try {
        const r = await fetch(url, { cache: "no-store" });
        if (!r.ok || !(r.headers.get("content-type") || "").includes("json")) continue;
        D = await r.json(); break;
      } catch { /* try next */ }
    }
    chips();
    if (D) renderAll();
    else $("o-reco").innerHTML = `<p class="empty">Results not found. Run the evaluation scripts first.</p>`;
  })();
}
