/* Results explorer: model picker, tabbed views. Data: /api/results (live) or results.json (snapshot). */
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
  let saved = null;
  try { saved = JSON.parse(localStorage.getItem("ecg.models") || "null"); } catch { /* storage unavailable */ }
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
    try { localStorage.setItem("ecg.models", JSON.stringify([...SEL])); } catch { /* storage unavailable */ }
    chips(); renderAll();
  });

  /* ---------- tabs ---------- */
  const VIEWS = ["overview", "accuracy", "calibration", "uncertainty", "robustness", "explain", "cases", "training"];
  let curView = null;
  function route() {
    const v = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : "overview";
    if (v === curView) return;
    closeFocus(true);
    const dir = curView ? Math.sign(VIEWS.indexOf(v) - VIEWS.indexOf(curView)) : 0;
    if (curView === "calibration") stopPlay();
    if (v === "calibration") rel.replay();
    for (const id of VIEWS) {
      const s = $(`v-${id}`), on = id === v;
      if (on) { s.hidden = false; s.style.setProperty("--dir", dir); s.classList.remove("enter"); void s.offsetWidth; s.classList.add("enter"); }
      else s.hidden = true;
    }
    document.querySelectorAll("#tabs a").forEach((a) => { const on = a.getAttribute("href") === `#${v}`; a.classList.toggle("on", on); a.setAttribute("aria-selected", on); a.tabIndex = on ? 0 : -1; if (on) a.scrollIntoView({ block: "nearest", inline: "nearest", behavior: "smooth" }); });
    if (curView && scrollY > 0) scrollTo({ top: 0, behavior: "smooth" });
    closeHelp();
    curView = v;
    document.body.dataset.view = v;
    if (D) renderAll();
  }
  $("tabs").addEventListener("keydown", (e) => {
    const fwd = e.key === "ArrowRight" || e.key === "ArrowDown", back = e.key === "ArrowLeft" || e.key === "ArrowUp";
    if (!fwd && !back) return;
    const i = VIEWS.indexOf(curView) + (fwd ? 1 : -1);
    if (i < 0 || i >= VIEWS.length) return;
    e.preventDefault(); location.hash = VIEWS[i];
    requestAnimationFrame(() => document.querySelector("#tabs a.on")?.focus());
  });

  /* ---------- focus mode: any chart panel opens centred and enlarged, with its view's controls ---------- */
  const layer = document.createElement("div");
  layer.className = "focus-layer";
  layer.innerHTML = `<div class="focus-back"></div><div class="focus-box" role="dialog" aria-modal="true" aria-label="Enlarged chart"><div class="focus-bar"><div class="focus-ctl"></div><button type="button" class="icon-btn focus-close" aria-label="Close enlarged view" title="Close (Esc)"><svg viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 2.5l7 7M9.5 2.5l-7 7"/></svg></button></div><div class="focus-slot"></div></div>`;
  document.body.appendChild(layer);
  let FX = null;
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const flip = (a, b) => `translate(${a.left + a.width / 2 - (b.left + b.width / 2)}px, ${a.top + a.height / 2 - (b.top + b.height / 2)}px) scale(${a.width / b.width})`;
  function openFocus(panel) {
    if (FX) closeFocus(true);
    hideTip();
    const ctl = panel.closest(".view")?.querySelector(".vhead .ctl");
    const r0 = panel.getBoundingClientRect();
    const ph = document.createElement("div"); ph.className = "panel-ph"; ph.style.height = `${r0.height}px`;
    panel.replaceWith(ph);
    let ctlPh = null;
    if (ctl) { ctlPh = document.createComment("ctl"); ctl.replaceWith(ctlPh); layer.querySelector(".focus-ctl").appendChild(ctl); }
    layer.querySelector(".focus-slot").appendChild(panel);
    panel.classList.add("focused");
    document.body.classList.add("focusing"); layer.classList.add("on");
    const r1 = panel.getBoundingClientRect();
    if (!still.matches) panel.animate([{ transform: flip(r0, r1), opacity: 0.7 }, { transform: "none", opacity: 1 }], { duration: 460, easing: "cubic-bezier(.2,.75,.2,1)" });
    FX = { panel, ph, ctl, ctlPh };
    if (curView === "calibration") segSync();
    layer.querySelector(".focus-close").focus({ preventScroll: true });
  }
  function closeFocus(instant) {
    if (!FX) return;
    const { panel, ph, ctl, ctlPh } = FX; FX = null;
    hideTip();
    const done = () => {
      panel.classList.remove("focused"); ph.replaceWith(panel);
      if (ctl) ctlPh.replaceWith(ctl);
      layer.classList.remove("on", "closing"); document.body.classList.remove("focusing");
      if (curView === "calibration") segSync();
      panel.querySelector(".zoom")?.focus({ preventScroll: true });
    };
    if (instant || still.matches) { done(); return; }
    layer.classList.add("closing");
    const a = panel.getBoundingClientRect(), b = ph.getBoundingClientRect();
    panel.animate([{ transform: "none", opacity: 1 }, { transform: flip(b, a), opacity: 0.6 }], { duration: 320, easing: "cubic-bezier(.4,0,.2,1)" }).onfinish = done;
  }
  layer.querySelector(".focus-back").addEventListener("click", () => closeFocus());
  layer.querySelector(".focus-close").addEventListener("click", () => closeFocus());
  addEventListener("keydown", (e) => { if (e.key === "Escape" && FX) closeFocus(); });
  const ZOOM_SVG = `<svg viewBox="0 0 12 12" aria-hidden="true"><path d="M7 1.5h3.5V5M5 10.5H1.5V7M10.5 1.5L7 5M1.5 10.5L5 7"/></svg>`;
  /* ---------- on-demand definitions ---------- */
  const HELP = {
    auroc: ["AUROC", "Area under the ROC curve: the probability that a randomly chosen ECG with the diagnosis is scored higher than a randomly chosen ECG without it, computed per class. 0.5 is chance, 1.0 is perfect ranking. It ignores the decision threshold and calibration. Macro is the unweighted mean over the five classes. Cell shade encodes the value on one scale for the whole table; hover a cell for its 95% patient-level bootstrap CI."],
    ece: ["Expected calibration error", "The gap between predicted probability and observed frequency, averaged over 15 equal-width probability bins and weighted by bin size. 0 means a predicted 0.7 comes true 70% of the time. Values are bias-corrected with the bootstrap, so very small values can sit at or slightly below zero. Temperature scaling divides each class logit by one constant fitted on fold 9: confidence changes, ranking (and therefore AUROC) does not."],
    dcov: ["Positive-class coverage", "Among ECGs that truly have the diagnosis, the share whose conformal prediction set contains \u201cpresent\u201d: P(1 \u2208 C | y = 1). Label-conditional conformal targets at least 1 \u2212 \u03b1 = 90% separately for positives and negatives. Ambiguity is the share of ECGs whose set is {0, 1}, i.e. the model does not commit for that label."],
    snr: ["Signal-to-noise ratio", "White Gaussian noise is added to every lead of the test ECGs. 20 dB is mild; 0 dB means the noise carries as much power as the signal. Models, temperatures and conformal thresholds stay frozen from clean data. The shaded band is the 95% patient-level bootstrap CI."],
    table: ["Held-out metrics", "Everything is measured on fold 10 (2,158 ECGs, 1,877 patients), which is never used for training, early stopping or calibration. The small figures under each value are the 95% CI from 1,000 patient-level bootstrap resamples. Coverage is the minimum over the four age bands. The last two columns are at 0 dB Gaussian noise; positive-class coverage there uses the signal-quality-aware conformal layer and flat-lead guard."],
    forest: ["Dot-and-whisker plot", "The dot is the estimate on the test fold; the line spans its 95% CI from 1,000 patient-level bootstrap resamples (all ECGs of one patient are drawn together). Overlapping lines do not mean two models are equal, because both are scored on the same patients and their errors are correlated. The paired comparison below tests the difference directly."],
    paired: ["Paired bootstrap difference", "A \u2212 B is computed on the same bootstrap resample for both models, so patient-to-patient variability cancels out. The line is the 95% percentile CI of the difference and p is the two-sided bootstrap p-value. An interval that excludes zero indicates a difference larger than resampling noise."],
    reliability: ["Reliability diagram", "Each marker is one of 10 equal-width probability bins: x is the mean predicted probability, y the observed positive rate, and marker area is proportional to the number of ECGs (bins with fewer than 5 are dropped). Points on the dashed diagonal are calibrated; below it the model is overconfident, above it underconfident. Hover a marker for its gap; click a legend entry to isolate a model."],
    ecegroup: ["ECE by subgroup", "ECE recomputed inside each sex and age subgroup of the test fold, with 95% patient-level bootstrap CIs. The scope selector switches between the class chosen above and the macro average. Small subgroups such as age < 40 have wide intervals, so a high estimate there is weaker evidence."],
    coverage: ["Conformal coverage", "The share of test ECGs whose prediction set contains the true label, for the selected label or the macro mean. Split conformal guarantees at least 1 \u2212 \u03b1 = 90% on average over the population, not inside every subgroup. Mondrian variants fit one threshold per group (sex, age band, label) to target 90% within each group. The dashed line marks the target."],
    trust: ["Corruptions and trust layer", "Corruptions are applied to the test ECGs only. The trust layer adds a signal-quality index (SQI) model, conformal thresholds calibrated separately by predicted signal quality, and a flat-lead guard that abstains when a lead carries no signal. Dashed lines show the same model without the layer. AUROC is a property of the scores and does not change with it."],
    ig: ["Lead attribution", "Signed contribution of each lead to the class logit, averaged over 40 test ECGs that have the diagnosis. Neural models use Integrated Gradients summed over time per lead; LightGBM uses TreeSHAP values of each lead's features summed per lead. Red raises the logit, blue lowers it. Colour is scaled per model, so compare patterns across rows rather than absolute intensity."],
    checks: ["Attribution sanity checks", "Completeness: attributions should add up to the logit difference from the baseline (exact for TreeSHAP). Lead deletion: removing leads in order of attribution should lower the logit in the same order (Spearman \u03c1 between attribution and logit drop). Weight randomisation: a network with random weights should give attributions unlike the trained one (low \u03c1)."],
    loss: ["Training loss", "Binary cross-entropy averaged over the five labels. Train (EMA) is the per-step loss smoothed with an exponential moving average; dev is computed on fold 8 after each epoch. Click a legend entry to hide a line, double-click to show it alone."],
    case: ["12-lead ECG", "The 10-second recording exactly as the selected model received it under the selected condition: limb leads on the left, chest leads on the right. A flat lead (electrode off) is drawn in red. For ECGs with explanations, on the clean recording, the shading shows Integrated Gradients for the chosen diagnosis: red raises the model's score, blue lowers it, smoothed over 0.09 s and scaled to the 99th percentile of this ECG. Hover the trace for time, amplitude and evidence."],
    answers: ["Calibrated answers", "Each diagnosis gets the model's temperature-scaled probability and a conformal answer: present, absent, or unsure when the evidence supports both at the 90% level. Answers are compared with the cardiologist label; unsure is never counted as wrong. With the trust layer on, the thresholds match the recording's signal-quality band, and a flat lead turns the whole result into a re-record request."],
    leads: ["Signal quality and lead contributions", "The quality band comes from a model that scores the ECG itself (no labels); each band holds a quarter of the calibration recordings, from Good to Very poor. Lead contributions are the signed sum of each lead's attribution to the selected diagnosis: Integrated Gradients for the neural models, TreeSHAP over each lead's features for LightGBM. They are available for 197 test ECGs on the clean recording."],
    stress: ["Stress test", "The same ECG and model under every recording condition: clean, white noise at 20 to 0 dB SNR, baseline wander, and each of the 12 leads disconnected. Each cell is the answer and probability for one diagnosis. A wrong answer is outlined. Models, temperatures and thresholds are frozen from clean data; the trust layer adapts the thresholds to signal quality and asks for a re-record when a lead is flat."],
    compare: ["Model comparison", "All four models on the same ECG and condition, in the stress-test layout. Results are for this one recording only; use the Accuracy and Uncertainty tabs for test-fold estimates with confidence intervals."],
    devauc: ["Dev AUROC", "Per-class AUROC on dev fold 8 after each epoch; the epoch with the highest macro AUROC is the one evaluated on the test fold. Click a legend entry to hide a class, double-click to isolate it, hover an epoch for values."],
  };
  const helpPop = $("help");
  let helpBtn = null;
  function closeHelp() { if (!helpBtn) return; helpBtn.setAttribute("aria-expanded", "false"); helpPop.hidden = true; helpBtn = null; }
  function openHelp(btn, key) {
    if (helpBtn === btn) { closeHelp(); return; }
    closeHelp();
    const [t, b] = HELP[key];
    $("help-t").textContent = t; $("help-b").textContent = b;
    helpPop.hidden = false;
    const r = btn.getBoundingClientRect(), w = helpPop.offsetWidth, h = helpPop.offsetHeight;
    helpPop.style.left = `${Math.max(12, Math.min(innerWidth - w - 12, r.right - w))}px`;
    helpPop.style.top = `${r.bottom + 8 + h > innerHeight - 8 ? Math.max(8, r.top - h - 8) : r.bottom + 8}px`;
    btn.setAttribute("aria-expanded", "true"); helpBtn = btn;
  }
  $("help-x").addEventListener("click", () => { const b = helpBtn; closeHelp(); b?.focus(); });
  document.addEventListener("click", (e) => { if (helpBtn && !helpPop.contains(e.target) && !helpBtn.contains(e.target)) closeHelp(); });
  addEventListener("keydown", (e) => { if (e.key === "Escape" && helpBtn) { const b = helpBtn; closeHelp(); b.focus(); e.stopImmediatePropagation(); } }, true);
  addEventListener("scroll", closeHelp, { passive: true });

  document.querySelectorAll(".panel").forEach((panel) => {
    const chart = panel.querySelector(".chart"), key = panel.dataset.help;
    if (!chart && !key) return;
    const head = panel.querySelector(".ph");
    let right = null;
    if (head) {
      right = document.createElement("span"); right.className = "ph-r";
      const cap = head.querySelector(".cap"); if (cap) right.appendChild(cap);
      head.appendChild(right);
    }
    if (key && HELP[key] && right) {
      const i = document.createElement("button");
      i.type = "button"; i.className = "icon-btn info"; i.textContent = "i";
      i.setAttribute("aria-label", `What is ${HELP[key][0]}?`); i.setAttribute("aria-expanded", "false"); i.title = "Definition";
      i.addEventListener("click", (e) => { e.stopPropagation(); openHelp(i, key); });
      right.appendChild(i);
    }
    if (!chart) return;
    const b = document.createElement("button");
    b.type = "button"; b.className = "icon-btn zoom"; b.innerHTML = ZOOM_SVG;
    b.setAttribute("aria-label", "Enlarge chart"); b.title = "Enlarge";
    b.addEventListener("click", () => { closeHelp(); openFocus(panel); });
    if (right) right.appendChild(b);
    else { b.classList.add("abs"); panel.appendChild(b); }
  });
  addEventListener("hashchange", route);

  /* ---------- overview ---------- */
  const ageKeys = GROUPS.filter((g) => g[0].startsWith("age")).map((g) => g[0]);
  const COLS = [
    { label: "AUROC", sub: "macro", get: (m) => D.accuracy[m]?.auroc_macro },
    { label: "AUPRC", sub: "macro", get: (m) => D.accuracy[m]?.auprc_macro },
    { label: "ECE", sub: "macro, TS", get: (m) => D.calibration.metrics[m]?.ts?.ece_macro },
    { label: "Coverage", sub: "min over age bands", pct: true, get: (m) => {
      const g = D.conformal.groups[m]?.label_cond; if (!g) return null;
      return ageKeys.map((k) => g[k]?.macro?.coverage).filter(Boolean).reduce((a, b) => (!a || b[0] < a[0] ? b : a), null);
    } },
    { label: "Ambiguity", sub: "rate", pct: true, get: (m) => D.conformal.summary[m]?.label_cond?.macro?.ambiguous },
    { label: "AUROC", sub: "0 dB SNR", get: (m) => D.robustness.corruption[m]?.noise_snr0?.auroc_macro },
    { label: "Pos. coverage", sub: "0 dB, SQI + guard", pct: true, get: (m) => D.robustness.trust[m]?.["qa+guard"]?.noise_snr0?.disease_coverage },
  ];
  const cfmt = (c, v) => (c.pct ? pct(v) : f(v));

  const oNoise = new LineChart($("o-noise"), { xLabel: "SNR", xDigits: 0, fy: (v) => f(v, 3) });
  const NOISE = ["clean", "noise_snr20", "noise_snr10", "noise_snr5", "noise_snr0"], NOISE_L = ["Clean", "20 dB", "10 dB", "5 dB", "0 dB"];
  const KIND = { lgbm: "Gradient boosting · handcrafted features", resnet1d: "1D CNN · trained from scratch", hubert: "Foundation model · frozen, linear probe", hubert_amp: "Foundation model · frozen, + amplitudes" };
  const argBy = (xs, key, dir = 1) => xs.reduce((a, x) => (key(x) != null && (a == null || dir * (key(x) - key(a)) > 0) ? x : a), null);
  function modelCards(ms) {
    const vals = ms.flatMap((m) => NOISE.map((s) => D.robustness.corruption[m]?.[s]?.auroc_macro?.[0])).filter((v) => v != null);
    const lo = Math.min(...vals), hi = Math.max(...vals), SW = 112, SH = 44;
    const sx = (i) => 4 + (i * (SW - 8)) / (NOISE.length - 1), sy = (v) => 4 + (1 - (v - lo) / (hi - lo || 1)) * (SH - 20);
    $("o-models").innerHTML = ms.map((m) => {
      const A = D.accuracy[m]?.auroc_macro, E = D.calibration.metrics[m]?.ts?.ece_macro, amb = D.conformal.summary[m]?.label_cond?.macro?.ambiguous;
      const cov0 = D.robustness.trust[m]?.["qa+guard"]?.noise_snr0?.disease_coverage;
      const pts = NOISE.map((s, i) => [i, D.robustness.corruption[m]?.[s]?.auroc_macro?.[0]]).filter((q) => q[1] != null);
      const line = pts.map((q, i) => `${i ? "L" : "M"}${sx(q[0]).toFixed(1)},${sy(q[1]).toFixed(1)}`).join("");
      const last = pts[pts.length - 1];
      const spark = pts.length > 1 ? `<svg class="spark" viewBox="0 0 ${SW} ${SH}" role="img" aria-label="Macro AUROC from clean to 0 dB noise"><path class="area" d="${line}L${sx(last[0]).toFixed(1)},${SH - 8}L${sx(0)},${SH - 8}Z"/><path d="${line}"/><circle cx="${sx(last[0]).toFixed(1)}" cy="${sy(last[1]).toFixed(1)}" r="3"/><text x="${SW - 2}" y="${SH}" text-anchor="end">0 dB ${f(last[1])}</text></svg>` : "";
      const st = (k, v, t) => `<div class="mstat" title="${t}"><span class="k">${k}</span><span class="v">${v}</span></div>`;
      return `<article class="mcard" style="--mc:${MC[m]}"><div class="mh"><span class="nm"><i></i>${esc(ML[m])}</span></div><span class="kind">${esc(KIND[m] || "")}</span>
        <div class="hero"><div class="hv">${f(A?.[0])}</div>${spark}<div class="hl">Macro AUROC · 95% CI ${f(A?.[1])}–${f(A?.[2])}</div></div>
        <div class="mstats">${st("ECE", f(E?.[0]), "Macro ECE after temperature scaling")}${st("Ambiguity", pct(amb?.[0]), "Share of label-level conformal sets equal to {0, 1}")}${st("Cov. 0 dB", pct(cov0?.[0]), "Positive-class coverage at 0 dB noise, SQI + flat-lead guard")}</div></article>`;
    }).join("");
  }
  const shade = (t) => `background:rgba(51,140,237,${(0.05 + 0.3 * Math.max(0, Math.min(1, t))).toFixed(3)})`;
  // classes × models table; cell tint encodes the value on a shared scale, CI in the tooltip
  const SN = { lgbm: "LightGBM", resnet1d: "xResNet1d", hubert: "HuBERT", hubert_amp: "+ amp." };
  function matrix(node, rows, ms, get, fmt, sub) {
    const vals = ms.flatMap((m) => rows.map((r) => get(m, r.key)?.[0])).filter((v) => v != null);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    node.innerHTML = `<thead><tr><th>Class</th>${ms.map((m) => `<th class="num"><span class="mh"><i style="background:${MC[m]}"></i>${esc(SN[m])}</span></th>`).join("")}</tr></thead><tbody>${
      rows.map((r) => `<tr class="${r.key === "macro" ? "mac" : ""}"><td>${esc(r.label)}${r.sub ? `<small>${esc(r.sub)}</small>` : ""}</td>${ms.map((m) => {
        const v = get(m, r.key);
        if (!v) return `<td class="num">–</td>`;
        const tip = `${ML[m]} · ${r.label}|${fmt(v[0])}|${v[1] != null ? `95% CI ${fmt(v[1])} – ${fmt(v[2])}` : ""}`;
        return `<td class="num cell-m" style="${shade((v[0] - lo) / (hi - lo || 1))}" data-tip="${esc(tip)}">${fmt(v[0])}${sub ? `<span class="ci">${sub(m, r.key)}</span>` : ""}</td>`;
      }).join("")}</tr>`).join("")}</tbody>`;
  }
  document.addEventListener("mousemove", (e) => {
    const t = e.target.closest?.("td[data-tip]");
    if (!t) { if (document.body.dataset.tipcell) { hideTip(); delete document.body.dataset.tipcell; } return; }
    const [h, v, ci] = t.dataset.tip.split("|");
    showTip(`<div class="t">${esc(h)}</div><div class="r"><span>Estimate</span><b>${esc(v)}</b></div>${ci ? `<div class="t" style="margin:4px 0 0">${esc(ci)}</div>` : ""}`, e.clientX, e.clientY);
    document.body.dataset.tipcell = 1;
  });

  function renderOverview() {
    const ms = models(), DS = D.dataset;
    if (DS) {
      const n = (v) => v.toLocaleString("en-US");
      $("o-facts").innerHTML = [
        ["Train + dev", n(DS.records.train), `folds 1–8 · ${n(DS.patients.train)} patients`],
        ["Calibration", n(DS.records.val), `fold 9 · ${n(DS.patients.val)} patients`],
        ["Test", n(DS.records.test), `fold 10 · ${n(DS.patients.test)} patients`],
        ["Models", String(ms.length), "selected for comparison"],
        ["Corruptions", "18", "4 noise · 2 wander · 12 zeroed leads"],
        ["Bootstrap", "1,000", "patient-level resamples"],
      ].map(([k, v, s]) => `<div class="fact"><span class="k">${k}</span><span class="v">${v}</span><span class="s">${s}</span></div>`).join("");
    }
    $("o-score").innerHTML = `<thead><tr><th>Model</th>${COLS.map((c) => `<th class="num">${esc(c.label)}<small>${esc(c.sub)}</small></th>`).join("")}</tr></thead><tbody>${
      ms.map((m) => `<tr><td><span class="mdl"><i style="background:${MC[m]}"></i>${esc(ML[m])}</span></td>${COLS.map((c) => {
        const v = c.get(m);
        return `<td class="num">${v ? `${cfmt(c, v[0])}<span class="ci">${cfmt(c, v[1])}–${cfmt(c, v[2])}</span>` : "–"}</td>`;
      }).join("")}</tr>`).join("")}</tbody>`;

    const pos = (c) => DS?.pos?.[c]?.test;
    const crow = [...CLASSES.map((c) => ({ key: c, label: c, sub: pos(c) != null ? `n+ ${pos(c)} (${pct(pos(c) / DS.records.test, 0)})` : "" })), { key: "macro", label: "Macro" }];
    matrix($("o-auc"), crow, ms, (m, k) => D.accuracy[m]?.[`auroc_${k}`], (v) => f(v));
    matrix($("o-ece"), crow, ms, (m, k) => D.calibration.metrics[m]?.ts?.[`ece_${k}`], (v) => f(v),
      (m, k) => `raw ${f(D.calibration.metrics[m]?.raw?.[`ece_${k}`]?.[0])}`);
    matrix($("o-cov"), crow.slice(0, 5), ms, (m, k) => D.conformal.summary[m]?.label_cond?.[k]?.coverage_pos, (v) => pct(v),
      (m, k) => `amb ${pct(D.conformal.summary[m]?.label_cond?.[k]?.ambiguous?.[0], 0)}`);

    modelCards(ms);
    // one-line takeaways, computed from the payload
    const mA = argBy(ms, (m) => D.accuracy[m]?.auroc_macro?.[0]), mAlo = argBy(ms, (m) => D.accuracy[m]?.auroc_macro?.[0], -1);
    const clsMean = (c) => ms.reduce((a, m) => a + (D.accuracy[m]?.[`auroc_${c}`]?.[0] ?? 0), 0) / ms.length;
    const hard = argBy(CLASSES, clsMean, -1);
    $("o-auc-t").innerHTML = ms.length > 1
      ? `Macro AUROC spans <b>${f(D.accuracy[mAlo].auroc_macro[0])}</b> (${esc(SN[mAlo])}) to <b>${f(D.accuracy[mA].auroc_macro[0])}</b> (${esc(SN[mA])}). Lowest class on average: <b>${hard}</b> (${f(clsMean(hard))}).`
      : `Macro AUROC <b>${f(D.accuracy[ms[0]].auroc_macro[0])}</b>. Lowest class: <b>${hard}</b> (${f(clsMean(hard))}).`;
    const eR = (m) => D.calibration.metrics[m]?.raw?.ece_macro?.[0], eT = (m) => D.calibration.metrics[m]?.ts?.ece_macro?.[0];
    const better = ms.filter((m) => eT(m) < eR(m)).length, worst = argBy(ms, eT);
    $("o-ece-t").innerHTML = `Temperature scaling lowers macro ECE for <b>${better} of ${ms.length}</b> model${ms.length > 1 ? "s" : ""}. Highest after scaling: <b>${esc(SN[worst])}</b> (${f(eT(worst))}).`;
    const cp = (m, c) => D.conformal.summary[m]?.label_cond?.[c]?.coverage_pos?.[0];
    const pairs = ms.flatMap((m) => CLASSES.map((c) => [m, c])), low = argBy(pairs, (q) => cp(...q), -1);
    const below = pairs.filter((q) => cp(...q) < 0.9).length;
    $("o-cov-t").innerHTML = `<b>${below} of ${pairs.length}</b> model × class cells fall below the 90% target; lowest: <b>${esc(SN[low[0]])} · ${low[1]}</b> (${pct(cp(...low))}).`;
    const drop = (m) => (D.robustness.corruption[m]?.noise_snr0?.auroc_macro?.[0] ?? NaN) - (D.robustness.corruption[m]?.clean?.auroc_macro?.[0] ?? NaN);
    const dS = argBy(ms, drop), dL = argBy(ms, drop, -1);
    $("o-noise-t").innerHTML = ms.length > 1
      ? `From clean to 0 dB, macro AUROC drops by <b>${f(-drop(dS))}</b> (${esc(SN[dS])}) to <b>${f(-drop(dL))}</b> (${esc(SN[dL])}).`
      : `From clean to 0 dB, macro AUROC drops by <b>${f(-drop(ms[0]))}</b>.`;

    const set = NOISE, lab = NOISE_L;
    oNoise.legend(ms.map((m) => ({ name: ML[m], color: MC[m] })));
    oNoise.update(ms.map((m) => {
      const p = set.map((s, i) => { const v = D.robustness.corruption[m]?.[s]?.auroc_macro; return v ? [i, v[0], v[1], v[2]] : [i, NaN]; });
      return { name: ML[m], color: MC[m], points: p, dots: true, width: 2, band: p.filter((q) => q[2] != null).map((q) => [q[0], q[2], q[3]]) };
    }), { xDomain: [-0.3, set.length - 0.7], xTicks: lab.map((l, i) => [i, l]) });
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
    const MET = met.toUpperCase(), mv = (m, k) => D.accuracy[m]?.[`${met}_${k}`]?.[0];
    const top = argBy(ms, (m) => mv(m, "macro")), cell = argBy(ms.flatMap((m) => CLASSES.map((c) => [m, c])), (q) => mv(...q), -1);
    $("a-take").innerHTML = `Highest macro ${MET}: <b>${esc(ML[top])}</b> (${f(mv(top, "macro"))}). Lowest single estimate: <b>${esc(SN[cell[0]])} · ${CN[cell[1]]}</b> (${f(mv(...cell))}).`;
    $("a-dtake").innerHTML = "";
    if (!pb) { $("a-delta").innerHTML = `<p class="empty">Select at least two models to compare.</p>`; return; }
    const rowsD = [...CLASSES, "macro"].map((k) => {
      let d = D.deltas.find((x) => x.metric === `auroc_${k}` && x.a === pa && x.b === pb), sign = 1;
      if (!d) { d = D.deltas.find((x) => x.metric === `auroc_${k}` && x.a === pb && x.b === pa); sign = -1; }
      return { k, d, sign };
    });
    if (!rowsD.some((r) => r.d)) { $("a-delta").innerHTML = `<p class="empty">This pair was not compared in the study.</p>`; return; }
    const sig = rowsD.filter((r) => r.d && (r.d.v[1] > 0 || r.d.v[2] < 0)), mac = rowsD.find((r) => r.k === "macro" && r.d);
    $("a-dtake").innerHTML = `<b>${sig.length} of ${rowsD.filter((r) => r.d).length}</b> intervals exclude zero${mac ? `; macro ΔAUROC <b>${mac.sign * mac.d.v[0] >= 0 ? "+" : "−"}${f(Math.abs(mac.d.v[0]))}</b> (p ${mac.d.p < 0.001 ? "< 0.001" : `= ${f(mac.d.p, 3)}`})` : ""}.`;
    const span = Math.max(0.02, ...rowsD.filter((r) => r.d).flatMap((r) => [Math.abs(r.d.v[1]), Math.abs(r.d.v[2])]));
    const P = (v) => `${50 + (50 * v) / span}%`;
    $("a-delta").innerHTML = `<div class="dl hdr"><span>ΔAUROC (A − B)</span><span class="axis"><span>−</span><span>+</span></span><span class="num">Δ</span><span class="num">p</span></div>` + rowsD.map(({ k, d, sign }) => {
      if (!d) return "";
      const [v, lo, hi] = sign > 0 ? d.v : [-d.v[0], -d.v[2], -d.v[1]];
      const col = v >= 0 ? MC[pa] : MC[pb];
      return `<div class="dl"><span class="${k === "macro" ? "b" : ""}">${k === "macro" ? "Macro" : CN[k]}</span><span class="track"><span class="zero"></span><span class="ci" style="left:${P(lo)};width:calc(${P(hi)} - ${P(lo)});background:${col}"></span><span class="pt" style="left:${P(v)};background:${col}"></span></span><span class="num">${Math.abs(v) < 5e-4 ? "" : v > 0 ? "+" : "−"}${f(Math.abs(v))}</span><span class="num">${d.p < 0.001 ? "<0.001" : f(d.p, 3)}</span></div>`;
    }).join("") + `<p class="note">Paired patient-level bootstrap, 1,000 resamples · 95% CI · two-sided p</p>`;
  }
  ["a-metric", "a-ma", "a-mb"].forEach((id) => $(id).addEventListener("change", renderAccuracy));

  /* ---------- calibration ---------- */
  // Reliability diagram: bins sized by ECG count, shaded over/under-confidence zones,
  // points glide between class / raw ↔ scaled (first draw rises from the diagonal), gap stem on hover.
  class Reliability {
    constructor(node) {
      this.node = node; this.cur = {}; this.target = {}; this.solo = null; this.hl = null; this.series = null;
      this.leg = document.createElement("div"); this.leg.className = "legend leg-i"; node.appendChild(this.leg);
      this.svg = el("svg", {}, node);
      this.svg.addEventListener("mousemove", (e) => { const r = this.svg.getBoundingClientRect(); this.hover = { px: e.clientX - r.left, py: e.clientY - r.top, cx: e.clientX, cy: e.clientY }; this.drawHover(); });
      this.svg.addEventListener("mouseleave", () => { this.hover = null; this.drawHover(); });
      this.leg.addEventListener("click", (e) => { const s = e.target.closest("[data-id]"); if (!s) return; this.solo = this.solo === s.dataset.id ? null : s.dataset.id; this.legend(); this.draw(); });
      this.leg.addEventListener("mouseover", (e) => { const s = e.target.closest("[data-id]")?.dataset.id || null; if (s !== this.hl) { this.hl = s; this.draw(); } });
      this.leg.addEventListener("mouseleave", () => { this.hl = null; this.draw(); });
      new ResizeObserver(() => this.draw()).observe(node);
    }
    legend() {
      this.leg.innerHTML = this.series.map((s) => `<span data-id="${s.id}" class="${this.solo && this.solo !== s.id ? "off" : ""}${this.solo === s.id ? " solo" : ""}"><i class="d" style="background:${s.color}"></i>${esc(s.name)}</span>`).join("") ;
    }
    replay() { this.cur = {}; }
    update(series) {
      this.series = series;
      if (this.solo && !series.some((s) => s.id === this.solo)) this.solo = null;
      this.legend();
      const first = !Object.keys(this.cur).length, from = {};
      for (const s of series) {
        const old = this.cur[s.id];
        from[s.id] = s.points.map((p) => {
          if (!old?.length) return [p[0], p[0], p[2]];                      // rise from perfect calibration
          let b = old[0]; for (const q of old) if (Math.abs(q[0] - p[0]) < Math.abs(b[0] - p[0])) b = q;
          return b.slice();
        });
        this.target[s.id] = s.points;
      }
      const ms = first ? 900 : 650, t0 = performance.now(), tok = (this.anim = {});
      const step = (now) => {
        if (this.anim !== tok) return;
        const k = ease(Math.min(1, (now - t0) / ms));
        this.cur = {};
        for (const s of series) this.cur[s.id] = s.points.map((p, i) => p.map((v, j) => from[s.id][i][j] + (v - from[s.id][i][j]) * k));
        this.draw();
        if (k < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }
    dim(id) { return (this.solo && this.solo !== id) || (this.hl && this.hl !== id); }
    draw() {
      if (!this.series) return;
      const W = this.node.clientWidth, H = Math.max(160, this.node.clientHeight - this.leg.offsetHeight - 4), svg = this.svg;
      if (W < 60) return;                                     // hidden view
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H); svg.textContent = "";
      const m = { l: 50, r: 14, t: 10, b: 36 };
      const X = (v) => m.l + v * (W - m.l - m.r), Y = (v) => H - m.b - v * (H - m.t - m.b);
      Object.assign(this, { X, Y, m, W, H });
      for (let t = 0; t <= 1.0001; t += 0.2) {
        el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "gl" }, svg);
        el("line", { x1: X(t), x2: X(t), y1: m.t, y2: H - m.b, class: "gl" }, svg);
        el("text", { x: m.l - 8, y: Y(t) + 3.5, "text-anchor": "end" }, svg).textContent = t.toFixed(1);
        el("text", { x: X(t), y: H - m.b + 15, "text-anchor": "middle" }, svg).textContent = t.toFixed(1);
      }
      el("text", { x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle", class: "ax" }, svg).textContent = "Predicted probability";
      el("text", { x: 0, y: 0, "text-anchor": "middle", class: "ax", transform: `translate(12 ${(m.t + H - m.b) / 2}) rotate(-90)` }, svg).textContent = "Observed frequency";
      el("line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), class: "diag" }, svg);
      const maxN = Math.max(1, ...this.series.flatMap((s) => s.points.map((p) => p[2])));
      const rad = (n) => 2.5 + Math.sqrt(n / maxN) * 6;
      const order = [...this.series].sort((a, b) => (a.id === (this.solo || this.hl)) - (b.id === (this.solo || this.hl)));
      for (const s of order) {
        const p = this.cur[s.id]; if (!p?.length) continue;
        const g = el("g", { opacity: this.dim(s.id) ? 0.12 : 1, class: "rs" }, svg);
        el("path", { d: p.map((q, i) => `${i ? "L" : "M"}${X(q[0]).toFixed(1)},${Y(q[1]).toFixed(1)}`).join(""), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }, g);
        for (const q of p) el("circle", { cx: X(q[0]), cy: Y(q[1]), r: rad(q[2]), fill: s.color, "fill-opacity": 0.85, stroke: css("--surface"), "stroke-width": 1.5 }, g);
      }
      this.rad = rad;
      this.hg = el("g", {}, svg);
      this.drawHover();
    }
    drawHover() {
      if (!this.hg) return;
      this.hg.textContent = "";
      if (!this.hover) { hideTip(); return; }
      const { X, Y } = this;
      let best = null;
      for (const s of this.series) {
        if (this.solo && this.solo !== s.id) continue;
        (this.target[s.id] || []).forEach((q) => {
          const d = Math.hypot(X(q[0]) - this.hover.px, Y(q[1]) - this.hover.py);
          if (d < 26 && (!best || d < best.d)) best = { d, s, q };
        });
      }
      if (!best) { hideTip(); return; }
      const { s, q } = best, gap = q[1] - q[0];
      el("line", { x1: X(q[0]), x2: X(q[0]), y1: Y(q[1]), y2: Y(q[0]), stroke: s.color, "stroke-width": 1.5, "stroke-dasharray": "3 3" }, this.hg);
      el("circle", { cx: X(q[0]), cy: Y(q[0]), r: 3, fill: css("--text-2") }, this.hg);
      el("circle", { cx: X(q[0]), cy: Y(q[1]), r: this.rad(q[2]) + 3, fill: "none", stroke: s.color, "stroke-width": 1.5 }, this.hg);
      showTip(`<div class="t">${esc(s.name)} · n = ${q[2].toLocaleString("en-US")}</div>
        <div class="r"><span>Mean predicted</span><b>${f(q[0], 2)}</b></div><div class="r"><span>Observed rate</span><b>${f(q[1], 2)}</b></div>
        <div class="r"><span>Observed − predicted</span><b>${gap >= 0 ? "+" : "−"}${f(Math.abs(gap), 3)}</b></div>`, this.hover.cx, this.hover.cy);
    }
  }

  const rel = new Reliability($("c-rel"));
  const cGrp = new DotWhisker($("c-grp"), { labelW: 92 });
  let CSTATE = "ts", playT = null;
  const seg = $("c-state");
  function segSync() {
    seg.querySelectorAll("button").forEach((b) => { const on = b.dataset.v === CSTATE; b.classList.toggle("on", on); b.setAttribute("aria-checked", on); });
    const a = seg.querySelector("button.on"), th = seg.querySelector(".thumb");
    if (a && a.offsetWidth) { th.style.width = `${a.offsetWidth}px`; th.style.transform = `translateX(${a.offsetLeft - 3}px)`; }
  }
  seg.addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; stopPlay(); CSTATE = b.dataset.v; renderCalibration(); });
  function stopPlay() { clearInterval(playT); playT = null; $("c-play").setAttribute("aria-pressed", false); $("c-play").querySelector("span").textContent = "Animate"; }
  $("c-play").addEventListener("click", () => {
    if (playT) { stopPlay(); return; }
    $("c-play").setAttribute("aria-pressed", true); $("c-play").querySelector("span").textContent = "Pause";
    const flip = () => { CSTATE = CSTATE === "ts" ? "raw" : "ts"; renderCalibration(); };
    flip(); playT = setInterval(flip, 1900);
  });

  const eceOf = (m, st, c) => D.calibration.metrics[m]?.[st]?.[`ece_${c}`]?.[0];
  function renderCalibration() {
    const c = $("c-class").value || "NORM", st = CSTATE;
    segSync();
    const ms = models().filter((m) => D.reliability[m]?.[st]);
    rel.update(ms.map((m) => ({ id: m, name: ML[m], color: MC[m], points: D.reliability[m][st][c] })));
    $("c-relcap").textContent = `${CN[c]} · ${st === "ts" ? "after" : "before"} temperature scaling`;

    // class-level ECE strip (numbers glide)
    const strip = $("c-ece"), key = ms.join(",") + document.documentElement.dataset.theme;
    if (strip.dataset.k !== key) {
      strip.innerHTML = `<span class="lab">ECE</span>` + ms.map((m) => `<span class="ev"><i style="background:${MC[m]}"></i>${esc(ML[m])}<b id="ece-${m}">–</b></span>`).join("");
      strip.dataset.k = key;
    }
    for (const m of ms) tween(`ece-${m}`, eceOf(m, st, c), (v) => f(v, 3), 600);

    // focus-mode reading guide, written from the data
    const fxRows = ms.map((m) => {
      const p = D.reliability[m][st][c], n = p.reduce((a, q) => a + q[2], 0);
      const bias = p.reduce((a, q) => a + q[2] * (q[1] - q[0]), 0) / n;
      const mx = Math.max(...p.map((q) => Math.abs(q[1] - q[0])));
      return `<tr><td><span class="mdl"><i style="background:${MC[m]}"></i>${esc(ML[m])}</span></td><td class="num">${f(eceOf(m, "raw", c), 3)}</td><td class="num">${f(eceOf(m, "ts", c), 3)}</td><td class="num">${bias >= 0 ? "+" : "−"}${f(Math.abs(bias), 3)}</td><td class="num">${f(mx, 3)}</td></tr>`;
    }).join("");
    $("c-relfx").innerHTML = `<span class="eyebrow">${esc(c)} · ${st === "ts" ? "temperature-scaled" : "raw"}</span><table class="fxt"><thead><tr><th>Model</th><th class="num">ECE raw</th><th class="num">ECE TS</th><th class="num">Bias</th><th class="num">Max gap</th></tr></thead><tbody>${fxRows}</tbody></table><p class="note">Bias = n-weighted mean (observed − predicted). Max gap over bins.</p>`;

    const bias = (m) => { const p = D.reliability[m][st][c], n = p.reduce((a, q) => a + q[2], 0); return p.reduce((a, q) => a + q[2] * (q[1] - q[0]), 0) / n; };
    const eLo = argBy(ms, (m) => eceOf(m, st, c), -1), eHi = argBy(ms, (m) => eceOf(m, st, c)), over = ms.filter((m) => bias(m) < 0).length;
    $("c-reltake").innerHTML = ms.length ? `${c} ECE ranges <b>${f(eceOf(eLo, st, c))}</b> (${esc(SN[eLo])}) to <b>${f(eceOf(eHi, st, c))}</b> (${esc(SN[eHi])}). Observed rate sits below predicted on average for <b>${over} of ${ms.length}</b>.` : "";
    const rows = [{ key: "all", label: "All patients", bold: true }, ...GROUPS.map(([k, l]) => ({ key: k, label: l }))];
    const scope = $("c-gscope").value;                     // "class" (selected class) or "macro"
    const gEce = (m, k) => {
      if (scope === "macro") {
        if (k === "all") return D.calibration.metrics[m]?.[st]?.ece_macro;
        const [v, g] = k.split(":"); return D.calibration.groups.find((x) => x.model === m && x.state === st && x.var === v && x.group === g)?.ece;
      }
      if (k === "all") return D.calibration.metrics[m]?.[st]?.[`ece_${c}`];
      return D.calibration.groups_by_class?.[m]?.[st]?.[c]?.[k];
    };
    cGrp.update(rows, ser(gEce, (m, k) => {
      const T = D.calibration.temperatures[m];
      return k === "all" && T ? `<div class="t" style="margin:4px 0 0">${scope === "macro" ? `T ${T.map((t) => f(t, 2)).join(" · ")}` : `T(${c}) = ${f(T[CLASSES.indexOf(c)], 2)}`}</div>` : "";
    }));
    const gp = models().flatMap((m) => GROUPS.map((g) => [m, g])), gw = argBy(gp, (q) => gEce(q[0], q[1][0])?.[0]);
    $("c-grptake").innerHTML = gw ? `Highest subgroup ECE: <b>${esc(SN[gw[0]])} · ${esc(gw[1][1])}</b> (${f(gEce(gw[0], gw[1][0])[0])}, ${f(gEce(gw[0], gw[1][0])[0] / gEce(gw[0], "all")[0], 1)}× its all-patient value).` : "";
    $("c-grpcap").textContent = `${scope === "macro" ? "macro" : c} · ${st === "ts" ? "scaled" : "raw"} · 95% CI`;
    $("c-grpfx").innerHTML = `<span class="eyebrow">Worst subgroup · ${scope === "macro" ? "macro" : c} · ${st === "ts" ? "temperature-scaled" : "raw"}</span><table class="fxt"><thead><tr><th>Model</th><th>Group</th><th class="num">ECE</th><th class="num">× all</th></tr></thead><tbody>${models().map((m) => {
      const all = gEce(m, "all")?.[0]; if (all == null) return "";
      const [wk, wl] = GROUPS.reduce((a, g) => ((gEce(m, g[0])?.[0] ?? -1) > (gEce(m, a[0])?.[0] ?? -1) ? g : a), GROUPS[0]);
      const w = gEce(m, wk)?.[0];
      return `<tr><td><span class="mdl"><i style="background:${MC[m]}"></i>${esc(ML[m])}</span></td><td>${esc(wl)}</td><td class="num">${f(w, 3)}</td><td class="num">${f(w / all, 1)}</td></tr>`;
    }).join("")}</tbody></table>`;
  }
  ["c-class", "c-gscope"].forEach((id) => $(id).addEventListener("change", renderCalibration));

  /* ---------- uncertainty ---------- */
  const METHODS = [
    ["label_cond", "Label-conditional"], ["marginal", "Marginal"], ["mondrian_sex", "Mondrian · sex"],
    ["mondrian_age", "Mondrian · age band"], ["label_age", "Mondrian · label × age"], ["joint", "Joint (5-label set)"],
  ];
  const uGrp = new DotWhisker($("u-grp"), { labelW: 92, fmt: (v) => pct(v), tick: (t) => `${Math.round(t * 100)}%` });
  const uCls = new DotWhisker($("u-cls"), { labelW: 150, fmt: (v) => pct(v), tick: (t) => `${Math.round(t * 100)}%` });
  function renderUncertainty() {
    const meth = $("u-method").value || "label_cond";
    let c = $("u-class").value || "macro";
    const clsOpts = meth === "joint" ? [["joint", CN.joint]] : [["macro", "Macro"], ...CLASSES.map((k) => [k, CN[k]])];
    if (!clsOpts.some((o) => o[0] === c)) c = clsOpts[0][0];
    opts($("u-class"), clsOpts, c);
    const tiles = models().map((m) => {
      const s = D.conformal.summary[m]?.[meth]?.[c];
      return s ? `<div class="mt"><span class="mdl"><i style="background:${MC[m]}"></i>${esc(ML[m])}</span><span><b>${pct(s.coverage?.[0])}</b> coverage</span><span><b>${pct(s.ambiguous?.[0])}</b> ambiguous</span></div>` : "";
    }).join("");
    $("u-desc").innerHTML = `<span class="mts">${tiles}</span>`;
    const rows = [{ key: "all", label: "All patients", bold: true }, ...GROUPS.map(([k, l]) => ({ key: k, label: l }))];
    uGrp.update(rows, ser((m, k) => (k === "all" ? D.conformal.summary[m]?.[meth]?.[c]?.coverage : D.conformal.groups[m]?.[meth]?.[k]?.[c]?.coverage),
      (m, k) => { const g = k === "all" ? D.conformal.summary[m]?.[meth]?.[c] : D.conformal.groups[m]?.[meth]?.[k]?.[c]; return g?.ambiguous ? `<div class="t" style="margin:4px 0 0">Ambiguous ${pct(g.ambiguous[0])}</div>` : ""; }),
    { ref: 0.9, refLabel: "1 − α" });
    const gc = (m, k) => (k === "all" ? D.conformal.summary[m]?.[meth]?.[c]?.coverage : D.conformal.groups[m]?.[meth]?.[k]?.[c]?.coverage)?.[0];
    const gq = models().flatMap((m) => GROUPS.map((g) => [m, g])).filter((q) => gc(q[0], q[1][0]) != null), gl = argBy(gq, (q) => gc(q[0], q[1][0]), -1);
    const nb = gq.filter((q) => gc(q[0], q[1][0]) < 0.9).length;
    $("u-gtake").innerHTML = gl ? `<b>${nb} of ${gq.length}</b> model × subgroup estimates fall below 90%; lowest: <b>${esc(SN[gl[0]])} · ${esc(gl[1][1])}</b> (${pct(gc(gl[0], gl[1][0]))}).` : "";
    const cq = meth === "joint" ? [] : models().flatMap((m) => CLASSES.map((k) => [m, k])).filter((q) => D.conformal.summary[q[0]]?.[meth]?.[q[1]]?.coverage_pos);
    const cl = argBy(cq, (q) => D.conformal.summary[q[0]][meth][q[1]].coverage_pos[0], -1);
    $("u-ctake").innerHTML = cl ? `Lowest positive-class coverage: <b>${esc(SN[cl[0]])} · ${CN[cl[1]]}</b> (${pct(D.conformal.summary[cl[0]][meth][cl[1]].coverage_pos[0])}).` : "";
    const crow = meth === "joint" ? [] : CLASSES.map((k) => ({ key: k, label: CN[k] }));
    uCls.update(crow, ser((m, k) => D.conformal.summary[m]?.[meth]?.[k]?.coverage_pos,
      (m, k) => { const s = D.conformal.summary[m]?.[meth]?.[k]; return s?.ambiguous ? `<div class="t" style="margin:4px 0 0">Ambiguous ${pct(s.ambiguous[0])}</div>` : ""; }),
    { ref: 0.9, refLabel: "1 − α", empty: "Not defined for the joint set" });
  }
  ["u-method", "u-class"].forEach((id) => $(id).addEventListener("change", renderUncertainty));

  /* ---------- robustness ---------- */
  const KINDS = {
    noise: { set: ["clean", "noise_snr20", "noise_snr10", "noise_snr5", "noise_snr0"], lab: ["Clean", "20 dB", "10 dB", "5 dB", "0 dB"], name: "Gaussian noise, SNR" },
    wander: { set: ["clean", "wander_0.5mV", "wander_1mV"], lab: ["Clean", "0.5 mV", "1 mV"], name: "Baseline wander, amplitude" },
    zero: { set: ["clean", ...LEADS.map((l) => `zero_${l}`)], lab: ["Clean", ...LEADS.map(LL)], name: "Zeroed lead" },
  };
  const RMET = [
    ["auroc", "AUROC (macro)", false], ["disease_coverage", "Positive-class coverage", true], ["coverage", "Coverage", true],
    ["ambiguous", "Ambiguity rate", true], ["abstain", "Abstention rate", true],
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
        series.push({ name: `${ML[m]} · SQI + guard`, color: MC[m], points: pts(true), dots: true, width: 2.2, band: pts(true).filter((p) => p[2] != null).map((p) => [p[0], p[2], p[3]]) });
        series.push({ name: `${ML[m]} · baseline`, color: MC[m], points: pts(false), width: 1.4, dash: "4 4", opacity: 0.55 });
      } else series.push({ name: ML[m], color: MC[m], points: pts(false), dots: true, width: 2.2, band: pts(false).filter((p) => p[2] != null).map((p) => [p[0], p[2], p[3]]) });
    }
    rChart.o.fy = (v) => (isP ? pct(v) : f(v, 3));
    rChart.o.yTick = isP ? (t) => `${Math.round(t * 100)}%` : null;
    rChart.o.xLabel = K.name;
    rChart.legend(met !== "auroc" && trust ? [...ms.map((m) => ({ name: ML[m], color: MC[m] })), { name: "dashed = baseline", color: css("--text-3"), static: true }] : ms.map((m) => ({ name: ML[m], color: MC[m] })));
    const hl = met === "coverage" || met === "disease_coverage" ? [{ y: 0.9, label: "1 − α" }] : [];
    rChart.update(series, { xDomain: [-0.3, K.set.length - 0.7], xTicks: K.lab.map((l, i) => [i, l]), hlines: hl });
    $("r-title").textContent = `${M[1]} · ${K.name}`;
    $("r-cap").textContent = met === "auroc" ? "95% CI · unaffected by SQI + guard" : trust ? "solid = SQI + guard · 95% CI" : "95% CI";
    $("r-guard").hidden = !guarded;
    {
      const fm = (v) => (isP ? pct(v) : f(v)), at = (m) => {
        if (kind !== "zero") return K.set.length - 1;
        let w = -Infinity, idx = 1;
        K.set.slice(1).forEach((s, i) => { const v = rGet(m, s, met, false)?.[0], c0 = rGet(m, "clean", met, false)?.[0]; if (v != null && c0 != null && Math.abs(v - c0) > w) { w = Math.abs(v - c0); idx = i + 1; } });
        return idx;
      };
      const chg = (m) => { const a = rGet(m, "clean", met, false)?.[0], b = rGet(m, K.set[at(m)], met, false)?.[0]; return a == null || b == null ? null : Math.abs(b - a); };
      const big = argBy(ms, chg);
      if (big) {
        const i = at(big), a = rGet(big, "clean", met, false)[0], b = rGet(big, K.set[i], met, false)[0], t = trust ? rGet(big, K.set[i], met, true)?.[0] : null;
        $("r-take").innerHTML = `Largest change: <b>${esc(SN[big])}</b>, ${fm(a)} clean → <b>${fm(b)}</b> at ${kind === "zero" ? `lead ${K.lab[i]} zeroed` : K.lab[i]}${t != null ? `; with SQI + guard <b>${fm(t)}</b>` : ""}${guarded ? "; the guard abstains on these ECGs" : ""}.`;
      } else $("r-take").innerHTML = "";
    }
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
      return `<div class="rc"><div class="mdl"><i style="background:${MC[m]}"></i>${esc(ML[m])}</div><div class="rc-k">${kind === "zero" ? `Worst zeroed lead: ${K.lab[idx]}` : `At ${K.lab[idx]}`}</div>
        <div class="rc-v">${fm(c0[0])}<span class="arr">→</span>${fm(v0[0])}${v1 && !guarded ? `<span class="arr">→</span><b>${fm(v1[0])}</b>` : ""}</div>
        <div class="rc-n">clean → corrupted${guarded ? ` · guard abstains ${pct(rGet(m, K.set[idx], "abstain", true)?.[0], 0)}` : v1 ? " → SQI + guard" : ""}</div></div>`;
    }).join("");
  }
  ["r-kind", "r-metric", "r-trust"].forEach((id) => $(id).addEventListener("change", renderRobustness));

  /* ---------- explainability ---------- */
  const heatNode = $("e-heat");
  new ResizeObserver(() => D && document.body.dataset.view === "explain" && renderHeat()).observe(heatNode);
  const rgb = (v) => (v.startsWith("#") ? [1, 3, 5].map((i) => parseInt(v.slice(i, i + 2), 16)) : v.split(",").map(Number));
  function divColor(t) {   // t in [-1, 1]: blue ← neutral grey → red (theme steps)
    const neg = rgb(css("--heat-neg")), pos = rgb(css("--heat-pos")), mid = rgb(css("--heat-mid"));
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
    if (!ms.length) { el("text", { x: W / 2, y: 40, "text-anchor": "middle", class: "empty" }, svg).textContent = "No attribution for the selected models"; return; }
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
        r.addEventListener("mousemove", (e) => showTip(`<div class="t">${esc(CN[cls])} · lead ${LL(l)}</div><div class="r"><span><i style="background:${MC[m]}"></i>${esc(ML[m])}</span><b>${v[0] >= 0 ? "+" : "−"}${f(Math.abs(v[0]), 3)}</b></div><div class="t" style="margin:4px 0 0">95% CI ${f(v[1], 3)} – ${f(v[2], 3)} logit</div>`, e.clientX, e.clientY));
        r.addEventListener("mouseleave", hideTip);
      });
    });
    $("e-cap").textContent = "logit units · colour scaled per model · label = max positive lead";
    const tops = ms.map((m) => { const row = D.explain.contrib[m][cls]; return [m, LEADS.reduce((a, l) => ((lc(row, l)?.[0] || 0) > (lc(row, a)?.[0] || 0) ? l : a), LEADS[0])]; });
    const cnt = {}; tops.forEach(([, l]) => { cnt[l] = (cnt[l] || 0) + 1; });
    const mode = Object.entries(cnt).sort((a, b) => b[1] - a[1])[0];
    $("e-take").innerHTML = tops.length ? `Strongest positive lead for ${esc(CN[cls])}: ${tops.map(([m, l]) => `${esc(SN[m])} <b>${LL(l)}</b>`).join(" · ")}${tops.length > 1 ? ` (${mode[1]} of ${tops.length} agree on ${LL(mode[0])})` : ""}.` : "";
  }
  function renderChecks() {
    const C = D.explain.checks, ms = models();
    const st = (ok, txt) => `<span class="st ${ok ? "ok" : "no"}">${txt} · ${ok ? "pass" : "fail"}</span>`;
    const blocks = [];
    if (ms.includes("lgbm")) blocks.push(`<div class="ck"><div class="mdl"><i style="background:${MC.lgbm}"></i>LightGBM</div><div class="ck-r"><span>Completeness</span>${st(true, "exact (TreeSHAP)")}</div></div>`);
    for (const m of ["resnet1d", "hubert"]) {
      if (!ms.includes(m)) continue;
      const del = C.deletion_spearman_signed?.[m], rnd = C.randomization_signed_lead_contributions?.[m], err = C.ig_abs_error_max?.[m], span = C.ig_span_median?.[m];
      blocks.push(`<div class="ck"><div class="mdl"><i style="background:${MC[m]}"></i>${esc(ML[m])}</div>
        <div class="ck-r"><span>Completeness</span>${st(err != null && span && err / span < 0.1, `max |err| ${f(err, 2)}`)}</div>
        <div class="ck-r"><span>Lead deletion, Spearman ρ</span>${st(del > 0.3, f(del, 2))}</div>
        ${rnd != null ? `<div class="ck-r"><span>Weight randomisation, ρ</span>${st(rnd < 0.3, f(rnd, 2))}</div>` : ""}</div>`);
    }
    const fh = C.flat_half_share;
    $("e-checks").innerHTML = (blocks.join("") || `<p class="empty">No attribution for the selected models.</p>`) +
      (fh && (ms.includes("hubert") || ms.includes("resnet1d")) ? `<p class="note">Attribution mass on flattest 50% of samples: ${ms.includes("resnet1d") ? `xResNet1d ${pct(fh.resnet1d, 0)}` : ""}${ms.includes("resnet1d") && ms.includes("hubert") ? " · " : ""}${ms.includes("hubert") ? `HuBERT-ECG ${pct(fh.hubert, 0)}` : ""}</p>` : "");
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
  window.ECG.focus = { open: (p) => openFocus(p), close: () => closeFocus() };
  document.addEventListener("ecg:theme", () => { chips(); renderAll(); });
  function initControls() {
    opts($("c-class"), CLASSES.map((c) => [c, CN[c]]), "NORM");
    opts($("u-method"), METHODS.map((m) => [m[0], m[1]]), "label_cond");
    opts($("r-metric"), RMET.map((m) => [m[0], m[1]]), "disease_coverage");
    opts($("e-class"), CLASSES.map((c) => [c, CN[c]]), "HYP");
    $("r-trust").checked = true;
  }
  (async function load() {
    initControls(); route();
    for (const url of ["/api/results", "results.json"]) {
      try {
        const r = await fetch(url, { cache: "no-store" });
        if (!r.ok || !(r.headers.get("content-type") || "").includes("json")) continue;
        D = await r.json(); break;
      } catch { /* fall through to the next source */ }
    }
    chips();
    if (D) renderAll();
    else $("o-score").innerHTML = `<tbody><tr><td class="empty">Results not found. Run the evaluation scripts first.</td></tr></tbody>`;
  })();
}
