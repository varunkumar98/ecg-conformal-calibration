/* ECG dashboard: shared chart helpers + live training monitor. Dependency-free.
   Live: Server-Sent Events from /api/stream (pushed when run logs change).
   Snapshot: ./state.json (static export). */
"use strict";
{
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  // Colours are read from the active theme; objects are mutated in place on a theme switch so every
  // module holding a reference picks up the new steps, then "ecg:theme" asks each view to redraw.
  const CC = {}, MC = {};
  function palette() {
    Object.assign(CC, { NORM: css("--c1"), MI: css("--c2"), STTC: css("--c3"), CD: css("--c4"), HYP: css("--c5") });
    Object.assign(MC, { lgbm: css("--c7"), resnet1d: css("--c6"), hubert: css("--c8"), hubert_amp: css("--c4") });
  }
  palette();
  const ML = { lgbm: "LightGBM", resnet1d: "xResNet1d", hubert: "HuBERT-ECG probe", hubert_amp: "HuBERT-ECG + amp." };
  const ORDER = ["lgbm", "resnet1d", "hubert", "hubert_amp"];
  const ACTIVE = new Set(["starting", "running", "evaluating"]);
  const NS = "http://www.w3.org/2000/svg";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const f = (v, d = 3) => (v == null || !Number.isFinite(+v) ? "–" : Number(v).toFixed(d));
  const ease = (t) => 1 - (1 - t) ** 3;
  const tip = $("tip");
  let clipId = 0;

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function dur(s) {
    if (s == null || !Number.isFinite(s) || s < 0) return "–";
    s = Math.round(s);
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
    return h ? `${h}h ${String(m).padStart(2, "0")}m` : m ? `${m}m ${String(r).padStart(2, "0")}s` : `${r}s`;
  }
  function ticks(lo, hi, n) {
    const span = hi - lo || 1, raw = span / n, mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => span / s <= n) || 10 * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(+v.toFixed(10));
    return out;
  }
  function showTip(html, x, y) {
    tip.innerHTML = html;
    tip.style.opacity = 1;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = `${Math.min(x + 14, innerWidth - w - 8)}px`;
    tip.style.top = `${Math.max(8, y - h - 12)}px`;
  }
  const hideTip = () => (tip.style.opacity = 0);
  const legendHtml = (items) => items.map((i) => `<span><i class="${i.dot ? "d" : ""}" style="background:${i.color}"></i>${esc(i.name)}</span>`).join("");

  /* ---------- animated number text ---------- */
  const tweens = new Map();
  function tween(id, value, fmt, ms = 650) {
    const node = $(id);
    if (value == null || !Number.isFinite(value)) { node.innerHTML = "–"; tweens.delete(id); return; }
    const prev = tweens.get(id);
    const from = prev ? prev.cur : value;
    const st = { cur: from };
    tweens.set(id, st);
    if (Math.abs(from - value) < 1e-12) { node.innerHTML = fmt(value); return; }
    const t0 = performance.now();
    const step = (now) => {
      if (tweens.get(id) !== st) return;
      const k = Math.min(1, (now - t0) / ms);
      st.cur = from + (value - from) * ease(k);
      node.innerHTML = fmt(st.cur);
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  /* ---------- persistent line chart with animated domain + crosshair ---------- */
  class LineChart {
    constructor(node, o) {
      this.node = node; this.o = o; this.series = []; this.all = []; this.dom = null; this.hover = null;
      this.hidden = new Set(); this.focus = null; this.items = [];
      this.leg = document.createElement("div"); this.leg.className = "legend leg-t"; node.appendChild(this.leg);
      // legend: click toggles a line, double-click shows only that line, hover highlights it
      this.leg.addEventListener("click", (e) => {
        const k = e.target.closest("[data-k]")?.dataset.k; if (k == null) return;
        if (e.detail > 1) return;                                       // handled by dblclick
        const keys = this.items.map((i) => i.name);
        if (this.hidden.has(k)) this.hidden.delete(k);
        else if (keys.filter((x) => !this.hidden.has(x)).length > 1) this.hidden.add(k);
        this.refresh();
      });
      this.leg.addEventListener("dblclick", (e) => {
        const k = e.target.closest("[data-k]")?.dataset.k; if (k == null) return;
        const keys = this.items.map((i) => i.name), solo = keys.every((x) => x === k || this.hidden.has(x)) && !this.hidden.has(k);
        this.hidden = new Set(solo ? [] : keys.filter((x) => x !== k));
        this.refresh();
      });
      this.leg.addEventListener("mouseover", (e) => { const k = e.target.closest("[data-k]")?.dataset.k ?? null; if (k !== this.focus) { this.focus = k; this.draw(); } });
      this.leg.addEventListener("mouseleave", () => { if (this.focus != null) { this.focus = null; this.draw(); } });
      this.svg = el("svg", {}, node);
      this.cid = `clip${++clipId}`;
      this.svg.addEventListener("mousemove", (e) => {
        const r = this.svg.getBoundingClientRect();
        this.hover = { px: e.clientX - r.left, cx: e.clientX, cy: e.clientY };
        this.drawHover();
      });
      this.svg.addEventListener("mouseleave", () => { this.hover = null; this.drawHover(); });
      this.ro = new ResizeObserver(() => this.draw());
      this.ro.observe(node);
    }
    owns(s, k) { return s.name === k || s.name.startsWith(`${k} ·`); }
    visible(s) { return !this.items.some((i) => this.hidden.has(i.name) && this.owns(s, i.name)); }
    legend(items) {
      this._items = items;
      this.items = items.filter((i) => !i.static);
      for (const k of [...this.hidden]) if (!this.items.some((i) => i.name === k)) this.hidden.delete(k);
      const h = items.map((i) => `<span${i.static ? ' class="static"' : ` data-k="${esc(i.name)}" class="${this.hidden.has(i.name) ? "off" : ""}"`}><i class="${i.dot ? "d" : ""}" style="background:${i.color}"></i>${esc(i.name)}</span>`).join("");
      if (h !== this._leg) { this.leg.innerHTML = h; this._leg = h; }
    }
    refresh() { this.legend(this._items || this.items); if (this._opt) this.update(this.all, this._opt); }
    update(series, opt = {}) {
      this.all = series; this._opt = opt;
      series = series.filter((s) => this.visible(s));
      this.series = series; this.vlines = opt.vlines || []; this.hlines = opt.hlines || []; this.diag = !!opt.diag;
      this.xTicks = opt.xTicks || null; this.headIdx = opt.head; this.emptyText = opt.empty;
      const pts = series.filter((s) => s.scale !== false).flatMap((s) => s.points).filter((p) => Number.isFinite(p[1]));
      if (!pts.length) { this.dom = null; this.draw(); return; }
      let [x0, x1] = opt.xDomain || [Math.min(...pts.map((p) => p[0])), Math.max(...pts.map((p) => p[0]))];
      if (x1 <= x0) x1 = x0 + 1;
      const band = pts.concat(series.flatMap((s) => (s.band || []).flatMap((b) => [[b[0], b[1]], [b[0], b[2]]])));
      let y0 = Math.min(...band.map((p) => p[1]), ...this.hlines.map((h) => h.y)), y1 = Math.max(...band.map((p) => p[1]), ...this.hlines.map((h) => h.y));
      const pad = (y1 - y0) * 0.1 || 0.01; y0 -= pad; y1 += pad;
      if (opt.yDomain) [y0, y1] = opt.yDomain;
      const tgt = [x0, x1, y0, y1];
      if (!this.dom) { this.dom = tgt; this.draw(); return; }
      const from = this.dom.slice(), t0 = performance.now(), token = (this.anim = {});
      const step = (now) => {
        if (this.anim !== token) return;
        const k = ease(Math.min(1, (now - t0) / 600));
        this.dom = from.map((v, i) => v + (tgt[i] - v) * k);
        this.draw();
        if (k < 1) requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }
    draw() {
      const W = this.node.clientWidth, H = Math.max(120, this.node.clientHeight - this.leg.offsetHeight - 4);
      const svg = this.svg;
      if (W < 60) return;                                   // hidden view
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.setAttribute("height", H);
      svg.textContent = "";
      this.hg = null;
      if (!this.dom) {
        el("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "empty" }, svg).textContent = this.emptyText || "Waiting for data";
        return;
      }
      const m = { l: 46, r: 14, t: 10, b: 24 }, [x0, x1, y0, y1] = this.dom;
      const X = (v) => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
      const Y = (v) => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
      Object.assign(this, { X, Y, m, W, H });
      const yt = ticks(y0, y1, 5);
      const yd = yt.length > 1 ? Math.min(4, Math.max(0, Math.ceil(-Math.log10(yt[1] - yt[0]) - 1e-9))) : 2;
      for (const t of yt) {
        if (t < y0 || t > y1) continue;
        el("line", { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t), class: "gl" }, svg);
        el("text", { x: m.l - 8, y: Y(t) + 3.5, "text-anchor": "end" }, svg).textContent = this.o.yTick ? this.o.yTick(t) : t.toFixed(yd);
      }
      const xt = this.xTicks ? this.xTicks : ticks(x0, x1, Math.max(3, Math.floor(W / 90))).map((t) => [t, t]);
      for (const [t, lab] of xt) {
        if (t < x0 - 1e-9 || t > x1 + 1e-9 || (!this.xTicks && X(t) > W - m.r - 14 - 5.6 * String(this.o.xLabel).length)) continue;   // keep clear of the axis label
        el("text", { x: X(t), y: H - m.b + 16, "text-anchor": "middle" }, svg).textContent = lab;
      }
      if (!this.xTicks) el("text", { x: W - m.r, y: H - m.b + 16, "text-anchor": "end", style: "fill:var(--text-3)" }, svg).textContent = this.o.xLabel;
      const defs = el("defs", {}, svg);
      el("rect", { x: m.l - 8, y: m.t - 8, width: W - m.l - m.r + 16, height: H - m.t - m.b + 16 }, el("clipPath", { id: this.cid }, defs));
      const g = el("g", { "clip-path": `url(#${this.cid})` }, svg);
      if (this.diag) el("line", { x1: X(Math.max(x0, y0)), y1: Y(Math.max(x0, y0)), x2: X(Math.min(x1, y1)), y2: Y(Math.min(x1, y1)), stroke: css("--text-3"), "stroke-dasharray": "4 4" }, g);
      for (const h of this.hlines) {
        el("line", { x1: m.l, x2: W - m.r, y1: Y(h.y), y2: Y(h.y), stroke: css("--text-2"), "stroke-dasharray": "5 4", opacity: 0.7 }, g);
        if (h.label) el("text", { x: W - m.r - 4, y: Y(h.y) - 5, "text-anchor": "end", style: "fill:var(--text-2)" }, g).textContent = h.label;
      }
      for (const s of this.series) for (const b of s.band || []) {
        if (this.focus != null && !this.owns(s, this.focus)) continue;
        el("line", { x1: X(b[0]), x2: X(b[0]), y1: Y(b[1]), y2: Y(b[2]), stroke: s.color, "stroke-width": 2, opacity: 0.45, "stroke-linecap": "round" }, g);
      }
      for (const v of this.vlines) {
        el("line", { x1: X(v.x), x2: X(v.x), y1: m.t, y2: H - m.b, stroke: css("--text-3"), "stroke-dasharray": "3 4" }, g);
        const nearRight = X(v.x) > W - m.r - 36;
        el("text", { x: X(v.x) + (nearRight ? -5 : 5), y: m.t + 9, "text-anchor": nearRight ? "end" : "start" }, g).textContent = v.label;
      }
      const fo = (s) => (this.focus != null && !this.owns(s, this.focus) ? 0.12 : 1);
      for (const s of this.series) {
        const p = s.points.filter((q) => Number.isFinite(q[1]));
        if (!p.length) continue;
        const gS = el("g", { opacity: fo(s), class: "rs" }, g);
        el("path", { d: p.map((q, i) => `${i ? "L" : "M"}${X(q[0]).toFixed(1)},${Y(q[1]).toFixed(1)}`).join(""), fill: "none", stroke: s.color,
          "stroke-width": s.width || 2, "stroke-linejoin": "round", "stroke-linecap": "round", opacity: s.opacity ?? 1,
          "stroke-dasharray": s.dash || "none", class: "ln" }, gS);
        if (s.dots) for (const q of p) el("circle", { cx: X(q[0]), cy: Y(q[1]), r: 3.5, fill: s.color, stroke: css("--surface"), "stroke-width": 1.5 }, gS);
      }
      if (this.headIdx != null) {
        const p = this.series[this.headIdx]?.points.filter((q) => Number.isFinite(q[1]));
        if (p?.length) {
          const q = p[p.length - 1], c = this.series[this.headIdx].color;
          el("circle", { cx: X(q[0]), cy: Y(q[1]), r: 7, fill: c, opacity: 0.35, class: "head" }, g);
          el("circle", { cx: X(q[0]), cy: Y(q[1]), r: 3.5, fill: c }, g);
        }
      }
      this.hg = el("g", {}, svg);
      this.drawHover();
    }
    drawHover() {
      if (!this.hg) return;
      this.hg.textContent = "";
      if (!this.hover || !this.dom) { hideTip(); return; }
      const { X, Y, m, W, H } = this, [x0, x1] = this.dom;
      const xv = x0 + ((this.hover.px - m.l) / (W - m.l - m.r)) * (x1 - x0);
      const rows = []; let xs = null;
      for (const s of this.series) {
        if (s.tip === false) continue;
        const p = s.points.filter((q) => Number.isFinite(q[1]));
        if (!p.length) continue;
        let b = p[0];
        for (const q of p) if (Math.abs(q[0] - xv) < Math.abs(b[0] - xv)) b = q;
        if (Math.abs(b[0] - xv) > (x1 - x0) * 0.06) continue;
        xs = xs ?? b[0];
        el("circle", { cx: X(b[0]), cy: Y(b[1]), r: 4.5, fill: s.color, stroke: css("--surface"), "stroke-width": 2 }, this.hg);
        rows.push(`<div class="r"><span><i style="background:${s.color}"></i>${esc(s.name)}</span><b>${this.o.fy(b[1], true)}</b></div>`);
      }
      if (!rows.length) { hideTip(); return; }
      el("line", { x1: X(xs), x2: X(xs), y1: m.t, y2: H - m.b, stroke: css("--text-3"), opacity: 0.5 }, this.hg);
      const xlab = this.xTicks ? (this.xTicks.find((t) => t[0] === xs) || [0, f(xs, this.o.xDigits)])[1] : f(xs, this.o.xDigits);
      showTip(`<div class="t">${this.o.xLabel} ${xlab}</div>${rows.join("")}`, this.hover.cx, this.hover.cy);
    }
  }

  window.ECG = { css, el, esc, f, ticks, showTip, hideTip, legendHtml, tween, LineChart, MC, ML, ORDER, CC, ease };

  /* ---------- theme ---------- */
  const themeBtn = $("theme");
  const themeLabel = () => { const d = document.documentElement.dataset.theme === "dark"; themeBtn.setAttribute("aria-label", d ? "Switch to light theme" : "Switch to dark theme"); themeBtn.title = d ? "Light theme" : "Dark theme"; };
  themeLabel();
  themeBtn.addEventListener("click", () => {
    const root = document.documentElement, next = root.dataset.theme === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    try { localStorage.setItem("ecg.theme", next); } catch { /* storage unavailable */ }
    palette(); themeLabel();
    const pc = $("perclass"); if (pc) delete pc.dataset.built;
    if (S) render(S);
    document.dispatchEvent(new Event("ecg:theme"));
  });

  const loss = new LineChart($("c-loss"), { xLabel: "epoch", xDigits: 2, fy: (v, t) => f(v, t ? 4 : 2) });
  const auc = new LineChart($("c-auc"), { xLabel: "epoch", xDigits: 0, fy: (v, t) => f(v, t ? 4 : 2) });

  /* ---------- state ---------- */
  let S = null, MODE = "live", selected = null, es = null;
  const lastSig = {};
  const changed = (key, val) => { const s = JSON.stringify(val); if (lastSig[key] === s) return false; lastSig[key] = s; return true; };

  function pill(cls, text) { $("pill").className = `pill ${cls}`; $("pilltext").textContent = text; }

  function renderSelector(s) {
    const cur = s.run?.status?.run_id;
    if (changed("sel", [s.runs.map((r) => [r.run_id, r.state]), cur])) {
      $("runsel").innerHTML = s.runs.map((r) => `<option value="${esc(r.run_id)}"${r.run_id === cur ? " selected" : ""}>${esc(r.run_id)} · ${esc(r.state)}</option>`).join("") || "<option>No runs</option>";
    }
  }

  function renderRun(s) {
    const run = s.run;
    if (!run) { $("runid").textContent = "No runs recorded"; return; }
    const st = run.status, ep = run.epochs, spe = st.steps_per_epoch || 1, active = ACTIVE.has(st.state);
    $("runid").textContent = st.run_id;
    const b = $("badge"); b.className = `badge ${st.state}`; b.textContent = st.state;
    $("runmeta").innerHTML = [["Model", ML[st.model] || st.model], ["Params", st.params_M ? `${f(st.params_M, 2)}M` : "–"], ["Train / dev", st.n_train ? `${st.n_train.toLocaleString("en-US")} / ${st.n_dev.toLocaleString("en-US")}` : "–"], ["Device", (st.device || "–").toUpperCase()]]
      .map(([k, v]) => `<span>${k} <b>${esc(v)}</b></span>`).join("");
    const total = (st.max_epochs || 1) * spe, done = st.state === "finished" ? total : st.global_step || 0;
    $("bar").style.width = `${Math.min(100, (100 * done) / total).toFixed(2)}%`;
    $("bar").classList.toggle("run", st.state === "running");
    const last = ep[ep.length - 1], prev = ep[ep.length - 2];

    // KPIs
    $("k-epoch").innerHTML = `${st.epoch ?? 0}<small> / ${st.max_epochs ?? "–"}</small>`;
    $("n-epoch").textContent = active ? `step ${st.step ?? 0} / ${spe}` : run.early_stop ? `early stop · best epoch ${st.best_epoch}` : st.state;
    tween("k-auc", last?.dev_auroc_macro, (v) => f(v, 4));
    $("n-auc").textContent = st.best_dev_auroc ? `best ${f(st.best_dev_auroc, 4)} · epoch ${st.best_epoch}` : "after first epoch";
    tween("k-dev", last?.dev_loss, (v) => f(v, 4));
    if (last && prev) {
      const d = last.dev_loss - prev.dev_loss;
      $("n-dev").innerHTML = `<span class="${d <= 0 ? "up" : "down"}">${d <= 0 ? "▼" : "▲"} ${f(Math.abs(d), 4)}</span> vs previous epoch`;
    } else $("n-dev").textContent = "after first epoch";
    let ema = null;
    for (const p of run.steps) ema = ema == null ? p[1] : 0.9 * ema + 0.1 * p[1];
    tween("k-train", ema, (v) => f(v, 4));
    $("n-train").textContent = last ? `epoch mean ${f(last.train_loss, 4)}` : "smoothed per step";
    tween("k-tput", st.samples_per_s, (v) => `${Math.round(v)}<small> ECG/s</small>`);
    $("n-tput").textContent = active ? "training throughput" : "last measured";
    tween("k-mem", st.rss_mb, (v) => `${Math.round(v)}<small> MB</small>`);
    $("n-mem").textContent = st.mps_mb ? `process RAM · MPS ${Math.round(st.mps_mb)} MB` : "process RAM";

    // charts
    const raw = run.steps.map((p) => [p[0] / spe, p[1]]);
    const emaPts = [];
    let e = null;
    for (const p of raw) { e = e == null ? p[1] : 0.9 * e + 0.1 * p[1]; emaPts.push([p[0], e]); }
    const xMax = Math.max(1, (st.global_step || 0) / spe, ...ep.map((r) => r.epoch));
    const best = st.best_epoch ? [{ x: st.best_epoch, label: "best" }] : [];
    loss.legend([{ name: "Train (EMA)", color: css("--c1") }, { name: "Train epoch mean", color: css("--c7") }, { name: "Dev", color: css("--c2") }]);
    loss.update([
      { name: "Train (EMA)", color: css("--c1"), points: emaPts, width: 2 },
      { name: "Train epoch mean", color: css("--c7"), points: ep.map((r) => [r.epoch, r.train_loss]), dots: true },
      { name: "Dev", color: css("--c2"), points: ep.map((r) => [r.epoch, r.dev_loss]), dots: true },
    ], { xDomain: [0, xMax], vlines: best, head: active ? 0 : null });
    const C = s.classes;
    auc.legend([...C.map((c) => ({ name: c, color: CC[c] })), { name: "Macro", color: css("--text") }]);
    auc.update([...C.map((c) => ({ name: c, color: CC[c], points: ep.map((r) => [r.epoch, r[`dev_auroc_${c}`]]), width: 1.6 })),
      { name: "Macro", color: css("--text"), points: ep.map((r) => [r.epoch, r.dev_auroc_macro]), width: 2.6, dots: true }],
    { xDomain: [1, Math.max(2, xMax)], vlines: best, head: active ? C.length : null, empty: "First epoch in progress" });

    // per-class panel (rows built once, then updated in place so bars glide)
    const pc = $("perclass");
    if (!pc.dataset.built) {
      pc.innerHTML = `<div class="pc hdr"><span>Class</span><span>AUROC</span><span class="num">Now</span><span class="num">Best</span><span class="num delta">Δ epoch</span></div>` +
        C.map((c) => `<div class="pc" id="pc-${c}"><span class="cls"><i style="background:${CC[c]}"></i>${c}</span><span class="track"><span class="fill" style="background:${CC[c]}"></span><span class="best"></span></span><span class="num now">–</span><span class="num dim bst">–</span><span class="num delta dl">–</span></div>`).join("");
      pc.dataset.built = 1;
    }
    const pos = (v) => `${Math.max(0, Math.min(100, ((v - 0.75) / 0.25) * 100)).toFixed(1)}%`;
    for (const c of C) {
      const row = $(`pc-${c}`), now = last?.[`dev_auroc_${c}`];
      const bestV = ep.length ? Math.max(...ep.map((r) => r[`dev_auroc_${c}`])) : null;
      row.querySelector(".fill").style.width = now ? pos(now) : "0%";
      row.querySelector(".best").style.left = bestV ? `calc(${pos(bestV)} - 1px)` : "-4px";
      row.querySelector(".now").textContent = f(now);
      row.querySelector(".bst").textContent = f(bestV);
      const d = now != null && prev ? now - prev[`dev_auroc_${c}`] : null;
      row.querySelector(".dl").innerHTML = d == null ? "–" : `<span class="${d >= 0 ? "up" : "down"}">${d >= 0 ? "+" : "−"}${f(Math.abs(d))}</span>`;
    }
    $("pc-cap").textContent = last ? `epoch ${last.epoch} · marker = best` : "";
  }

  function runCells(r) {
    return [esc(r.run_id), esc(ML[r.model] || r.model), `<span class="badge ${esc(r.state)}">${esc(r.state)}</span>`, r.epoch ?? "–",
      f(r.best_dev_auroc, 4), f(r.test_auroc_macro), dur(r.train_s),
      r.started ? new Date(r.started * 1000).toLocaleString("en-US", { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "–"];
  }
  function renderRuns(s) {
    const cur = s.run?.status?.run_id, tbl = $("runs");
    $("runs-cap").textContent = `${s.runs.length} recorded`;
    // Rebuild only when the set/order of runs changes; otherwise patch cells in place,
    // so rows don't flicker or swallow clicks while a run streams updates.
    if (changed("runs-keys", s.runs.map((r) => r.run_id))) {
      const num = [false, false, false, true, true, true, true, true];
      tbl.innerHTML = `<thead><tr>${["Run", "Model", "State", "Epochs", "Best dev AUROC", "Test macro AUROC", "Train time", "Started"].map((h, i) => `<th${num[i] ? ' class="num"' : ""}>${h}</th>`).join("")}</tr></thead><tbody>${
        s.runs.map((r) => `<tr data-run="${esc(r.run_id)}">${runCells(r).map((c, i) => `<td${num[i] ? ' class="num"' : ""}>${c}</td>`).join("")}</tr>`).join("")}</tbody>`;
    }
    for (const r of s.runs) {
      const tr = tbl.querySelector(`tr[data-run="${CSS.escape(r.run_id)}"]`);
      if (!tr) continue;
      tr.classList.toggle("cur", r.run_id === cur);
      runCells(r).forEach((c, i) => { if (tr.cells[i].innerHTML !== String(c)) tr.cells[i].innerHTML = c; });
    }
  }

  function render(s) {
    S = s;
    const nActive = s.runs.filter((r) => ACTIVE.has(r.state)).length;
    const viewingActive = ACTIVE.has(s.run?.status?.state);
    $("pill").hidden = MODE === "snapshot";                // static export: no connection status
    if (MODE === "snapshot") { /* nothing to report */ }
    else if (nActive) pill("live", viewingActive ? "Live" : `Live · ${nActive} run training`);
    else pill("", "Connected · idle");
    renderSelector(s); renderRun(s); renderRuns(s); clock();
  }

  // 1 s clock: elapsed / remaining tick smoothly between server pushes
  function clock() {
    const st = S?.run?.status;
    if (!st) return;
    const now = Date.now() / 1000, active = ACTIVE.has(st.state) && MODE === "live";
    const ep = S.run.epochs, last = ep[ep.length - 1];
    $("progleft").textContent = st.state === "finished"
      ? `${S.run.early_stop ? `Early-stopped at epoch ${S.run.early_stop.epoch}` : `Completed ${st.epoch} epochs`} · best epoch ${st.best_epoch}${S.run.final ? ` · test macro AUROC ${f(S.run.final.test_auroc_macro)}` : ""}`
      : `Epoch ${st.epoch ?? 0} of ${st.max_epochs ?? "–"}${last ? ` · last epoch ${f(last.epoch_s, 0)} s` : ""}`;
    const elapsed = active ? now - st.started : st.state === "finished" && st.train_s ? st.train_s : st.updated - st.started;
    const eta = active && st.eta_s != null ? st.eta_s - (now - st.updated) : null;
    $("progright").textContent = `${st.state === "finished" ? "Trained in" : "Elapsed"} ${dur(elapsed)}${eta != null ? ` · ≤ ${dur(eta)} remaining (early stopping may end sooner)` : ""}`;
    $("updated").textContent = MODE === "live" ? `Last update ${new Date((S.generated || now) * 1000).toLocaleTimeString("en-US")}` : "";
  }
  setInterval(clock, 1000);

  /* ---------- transport ---------- */
  let SNAP = null;
  function connect() {
    if (es) es.close();
    es = new EventSource(`/api/stream${selected ? `?run=${encodeURIComponent(selected)}` : ""}`);
    es.onmessage = (e) => { MODE = "live"; render(JSON.parse(e.data)); };
    es.onerror = () => pill("off", "Reconnecting");
  }
  function select(id) {
    selected = id;
    if (MODE === "snapshot") { if (SNAP.details?.[id]) render({ ...SNAP, run: SNAP.details[id] }); }
    else connect();
  }
  $("runsel").addEventListener("change", (e) => select(e.target.value));
  $("runs").addEventListener("click", (e) => { const tr = e.target.closest("tr[data-run]"); if (tr) select(tr.dataset.run); });

  (async function start() {
    try {
      const r = await fetch("/api/state", { cache: "no-store" });
      if (!r.ok || !(r.headers.get("content-type") || "").includes("json")) throw new Error("no api");
      render(await r.json());
      connect();
    } catch {
      try {
        const r = await fetch("state.json", { cache: "no-store" });
        if (!r.ok) throw new Error("no snapshot");
        SNAP = await r.json(); MODE = "snapshot";
        render(SNAP);
      } catch { pill("off", "Disconnected"); }
    }
  })();
}
