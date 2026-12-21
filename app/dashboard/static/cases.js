/* Case explorer: one held-out test ECG at a time, every model and recording condition.
   Data: cases/index.json, cases/sig/<id>.bin, cases/attr/<id>.json (scripts/93_explorer_data.py). */
"use strict";
{
  const { el, esc, showTip, hideTip, MC, ML } = window.ECG;
  const $ = (id) => document.getElementById(id);
  const ANS = ["absent", "present", "unsure", "no answer"];
  const QN = ["Good", "Fair", "Poor", "Very poor"];
  const SHORT = { clean: "Clean", noise_snr20: "Noise 20 dB", noise_snr10: "Noise 10 dB", noise_snr5: "Noise 5 dB", noise_snr0: "Noise 0 dB",
    "wander_0.5mV": "Wander 0.5 mV", wander_1mV: "Wander 1 mV" };
  const KIND = { lgbm: "handcrafted ECG features", resnet1d: "trained from scratch", hubert: "frozen, linear probe", hubert_amp: "frozen, + amplitude features" };
  const LL = (l) => l.replace("AV", "aV");
  const short = (s) => SHORT[s] || `Lead ${LL(s.slice(5).toUpperCase())} off`;

  let X = null, loading = null, order = [], pos = {};
  const S = { show: "all", j: 0, set: "clean", model: "resnet1d", trust: true, pane: "diag", exp: null };
  const sigCache = new Map(), attrCache = new Map();
  let token = 0;

  /* ---------- data access ---------- */
  const id = (j) => X.ecg[j];
  const truth = (j) => [...X.y[j]].map(Number);
  const probs = (m, s, j) => X.prob[m][s].slice(5 * j, 5 * j + 5).map((v) => v / 10000);
  const answers = (m, s, j, trust) => [...X.answer[m][s][trust ? "trust" : "std"].slice(5 * j, 5 * j + 5)].map(Number);
  const rerecord = (s, j, trust) => trust && X.rerecord[s][j] === "1";
  const flat = (s, j) => X.flat[s][id(j)] || [];
  const labels = (j) => X.classes.filter((c, k) => X.y[j][k] === "1");
  const exClasses = (j) => X.explained[id(j)] || [];
  const right = (a, y) => (a === 1 && y === 1) || (a === 0 && y === 0);
  const wrong = (a, y) => (a === 1 && y === 0) || (a === 0 && y === 1);
  function tally(ans, y) { const n = { right: 0, unsure: 0, wrong: 0 }; ans.forEach((a, k) => { n[right(a, y[k]) ? "right" : wrong(a, y[k]) ? "wrong" : "unsure"] += 1; }); return n; }

  async function getSig(e) {
    if (!sigCache.has(e)) sigCache.set(e, fetch(`cases/sig/${e}.bin`).then((r) => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }).then((b) => new Int16Array(b)));
    return sigCache.get(e);
  }
  async function getAttr(e) {
    if (!X.explained[e]) return null;
    if (!attrCache.has(e)) attrCache.set(e, fetch(`cases/attr/${e}.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null));
    return attrCache.get(e);
  }
  function signal(buf, s) {           // -> 12 Float32Array (mV)
    const T = X.samples, base = s.startsWith("zero_") ? "clean" : s, k = X.stored.indexOf(base);
    const off = s.startsWith("zero_") ? X.leads.map((l) => l.toUpperCase()).indexOf(s.slice(5).toUpperCase()) : -1;
    return X.leads.map((_, l) => {
      const a = new Float32Array(T);
      if (l !== off) for (let t = 0; t < T; t++) a[t] = buf[(k * 12 + l) * T + t] / 1000;
      return a;
    });
  }

  /* ---------- lists and controls ---------- */
  function ids(show) {
    let js = show === "explained" ? order.filter((j) => exClasses(j).length) : order;
    if (X.classes.includes(show)) { const k = X.classes.indexOf(show); js = js.filter((j) => X.y[j][k] === "1"); }
    return js;
  }
  const optLabel = (j) => `ECG ${id(j)} · ${labels(j).join(", ") || "no label"}${exClasses(j).length ? " · explained" : ""}`;
  function fillEcg() {
    const js = ids(S.show);
    if (!js.includes(S.j)) S.j = js[0];
    $("x-ecg").innerHTML = js.map((j) => `<option value="${j}"${j === S.j ? " selected" : ""}>${esc(optLabel(j))}</option>`).join("");
  }
  function step(d) { const js = ids(S.show), i = js.indexOf(S.j); S.j = js[(i + d + js.length) % js.length]; $("x-ecg").value = S.j; render(); }
  function initControls() {
    const n = (c) => X.y.filter((y) => y[X.classes.indexOf(c)] === "1").length;
    $("x-show").innerHTML = [["all", `All (${X.ecg.length})`], ["explained", `With explanations (${Object.keys(X.explained).length})`]]
      .concat(X.classes.map((c) => [c, `${X.class_names[c]} (${n(c)})`])).map(([v, t]) => `<option value="${v}">${esc(t)}</option>`).join("");
    $("x-set").innerHTML = X.settings.map((s) => `<option value="${s}">${esc(X.setting_labels[s])}</option>`).join("");
    $("x-model").innerHTML = X.models.map((m) => `<option value="${m}">${esc(X.model_names[m])}</option>`).join("");
    $("x-model").value = S.model; $("x-set").value = S.set; $("x-trust").checked = S.trust;
    $("x-sub").textContent = `${X.ecg.length} of the ${X.n_test.toLocaleString("en-US")} held-out test ECGs, including all ${Object.keys(X.explained).length} with explanations`;
    fillEcg();
    $("x-show").addEventListener("change", (e) => { S.show = e.target.value; fillEcg(); render(); });
    $("x-ecg").addEventListener("change", (e) => { S.j = +e.target.value; render(); });
    $("x-set").addEventListener("change", (e) => { S.set = e.target.value; render(); });
    $("x-model").addEventListener("change", (e) => { S.model = e.target.value; render(); });
    $("x-trust").addEventListener("change", (e) => { S.trust = e.target.checked; render(); });
    $("x-exp").addEventListener("change", (e) => { S.exp = e.target.value; render(); });
    $("x-prev").addEventListener("click", () => step(-1));
    $("x-next").addEventListener("click", () => step(1));
    $("x-rand").addEventListener("click", () => { const js = ids(S.show).filter((j) => j !== S.j); if (js.length) { S.j = js[Math.floor(Math.random() * js.length)]; $("x-ecg").value = S.j; render(); } });
    $("x-tabs").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { S.pane = b.dataset.v; render(); } });
    $("x-stress").addEventListener("click", (e) => { const r = e.target.closest("tr[data-s]"); if (r) { S.set = r.dataset.s; $("x-set").value = S.set; render(); } });
    $("x-compare").addEventListener("click", (e) => { const r = e.target.closest("tr[data-m]"); if (r) { S.model = r.dataset.m; $("x-model").value = S.model; render(); } });
    addEventListener("keydown", (e) => {
      if (document.body.dataset.view !== "cases" || e.altKey || e.metaKey || e.ctrlKey) return;
      if (e.target.closest("select, input, textarea, #tabs, .focus-layer")) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); step(-1); } else if (e.key === "ArrowRight") { e.preventDefault(); step(1); }
    });
  }

  /* ---------- shared pieces ---------- */
  const chipColor = (a) => (a === 0 ? "rgb(var(--heat-neg))" : a === 1 ? "rgb(var(--heat-pos))" : "var(--text-3)");
  const chip = (a, wr) => `<span class="xchip${wr ? " wr" : ""}" style="--c:${chipColor(a)}">${ANS[a]}</span>`;
  function divColor(t) {
    const g = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
    const rgb = (v) => (v.startsWith("#") ? [1, 3, 5].map((i) => parseInt(v.slice(i, i + 2), 16)) : v.split(",").map(Number));
    const neg = rgb(g("--heat-neg")), pos = rgb(g("--heat-pos")), mid = rgb(g("--heat-mid"));
    const c = t >= 0 ? pos : neg, k = Math.min(1, Math.abs(t)) ** 0.8;
    return `rgb(${mid.map((v, i) => Math.round(v + (c[i] - v) * k)).join(",")})`;
  }
  function tallyHtml(n) {
    return `<b>${n.right}</b>/5 right${n.unsure ? ` · ${n.unsure} unsure` : ""}${n.wrong ? ` · <span class="xbad">${n.wrong} wrong</span>` : ""}`;
  }
  function grid(first, rows, j) {
    const y = truth(j);
    const head = X.classes.map((c, k) => `<th>${esc(X.class_names[c])}<small>label: ${y[k] ? "present" : "absent"}</small></th>`).join("");
    const body = rows.map((r) => {
      const lead = `<td class="rl"><b>${r.dot ? `<i style="background:${r.dot}"></i>` : ""}${esc(r.name)}</b><small>${esc(r.sub)}</small></td>`;
      const cells = r.rerecord
        ? `<td colspan="5" class="xrr">Re-record requested: flat lead ${esc(r.flat.map(LL).join(", "))}, no diagnosis issued</td><td class="tl">–</td>`
        : r.ans.map((a, k) => `<td>${chip(a, wrong(a, y[k]))}<small>${Math.round(100 * r.p[k])}%${wrong(a, y[k]) ? " · wrong" : ""}</small></td>`).join("") + `<td class="tl">${tallyHtml(tally(r.ans, y))}</td>`;
      return `<tr ${r.attr} class="${r.sel ? "cur" : ""}" title="${esc(r.title)}">${lead}${cells}</tr>`;
    }).join("");
    return `<table class="gx"><thead><tr><th>${first}</th>${head}<th>Result</th></tr></thead><tbody>${body}</tbody></table>`;
  }

  /* ---------- Diagnose ---------- */
  function drawEcg(sig, ig, j) {
    const node = $("x-ecgc");
    const W = node.clientWidth, H = node.clientHeight;
    if (W < 60) return;
    const cols = W < 640 ? 1 : 2, rows = 12 / cols, gx = 18, axH = 22;
    const cw = (W - gx * (cols - 1)) / cols, ch = (H - axH) / rows, T = X.samples, dur = T / X.fs;
    const fl = flat(S.set, j);
    node.textContent = "";
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, height: H, class: "ecgsvg" }, node);
    const cells = [];
    for (let l = 0; l < 12; l++) {
      const c = cols === 2 ? (l < 6 ? 0 : 1) : 0, r = cols === 2 ? l % 6 : l;
      const x0 = c * (cw + gx), y0 = r * ch, x = sig[l];
      let lo = Infinity, hi = -Infinity; for (const v of x) { if (v < lo) lo = v; if (v > hi) hi = v; }
      const pad = Math.max(0.25, (hi - lo) * 0.12); lo -= pad; hi += pad;
      const sx = (t) => x0 + (t / (T - 1)) * cw, sy = (v) => y0 + 3 + (1 - (v - lo) / (hi - lo)) * (ch - 6);
      const g = el("g", {}, svg);
      el("rect", { x: x0, y: y0 + 1, width: cw, height: ch - 2, rx: 6, class: "bg" }, g);
      for (let s = 1; s < dur; s++) el("line", { x1: x0 + (s / dur) * cw, x2: x0 + (s / dur) * cw, y1: y0 + 1, y2: y0 + ch - 1, class: "gl" }, g);
      if (ig) {
        const n = ig[l].length, w = cw / n;
        for (let i = 0; i < n; i++) if (Math.abs(ig[l][i]) >= 4) el("rect", { x: x0 + i * w, y: y0 + 1, width: w + 0.4, height: ch - 2, fill: divColor(ig[l][i] / 100), class: "sh" }, g);
      }
      const isFlat = fl.includes(X.leads[l]);
      let d = ""; for (let t = 0; t < T; t++) d += `${t ? "L" : "M"}${sx(t).toFixed(1)},${sy(x[t]).toFixed(1)}`;
      el("path", { d, class: `tr${isFlat ? " flat" : ""}` }, g);
      el("text", { x: x0 + 7, y: y0 + 15, class: "ld" }, g).textContent = LL(X.leads[l]);
      if (isFlat) el("text", { x: x0 + cw / 2, y: y0 + ch / 2 - 6, "text-anchor": "middle", class: "fl" }, g).textContent = "flat: electrode off";
      const cross = el("line", { x1: x0, x2: x0, y1: y0 + 1, y2: y0 + ch - 1, class: "xh" }, g);
      cells.push({ l, x0, y0, cross });
    }
    for (let c = 0; c < cols; c++) {
      const x0 = c * (cw + gx);
      for (let s = 0; s <= dur; s += 2) el("text", { x: x0 + (s / dur) * cw, y: H - 6, "text-anchor": s === 0 ? "start" : s === dur ? "end" : "middle", class: "ax" }, svg).textContent = `${s} s`;
    }
    const hit = el("rect", { x: 0, y: 0, width: W, height: H - axH, fill: "transparent" }, svg);
    hit.addEventListener("mousemove", (e) => {
      const b = svg.getBoundingClientRect(), px = (e.clientX - b.left) * (W / b.width), py = (e.clientY - b.top) * (H / b.height);
      const c = cols === 2 && px > cw + gx / 2 ? 1 : 0, r = Math.min(rows - 1, Math.max(0, Math.floor(py / ch)));
      const l = cols === 2 ? c * 6 + r : r, t = Math.max(0, Math.min(T - 1, Math.round(((px - c * (cw + gx)) / cw) * (T - 1))));
      for (const k of cells) { const xx = (cols === 2 ? (k.l < 6 ? 0 : 1) : 0) === c ? k.x0 + (t / (T - 1)) * cw : -10; k.cross.setAttribute("x1", xx); k.cross.setAttribute("x2", xx); }
      const ev = ig ? ig[l][Math.min(ig[l].length - 1, Math.floor((t / T) * ig[l].length))] / 100 : null;
      showTip(`<div class="t">Lead ${LL(X.leads[l])} · ${(t / X.fs).toFixed(2)} s</div><div class="r"><span>Amplitude</span><b>${sig[l][t].toFixed(2)} mV</b></div>${ev != null ? `<div class="r"><span>Evidence for ${esc(X.class_names[S.exp])}</span><b>${ev >= 0 ? "+" : "−"}${Math.abs(ev).toFixed(2)}</b></div>` : ""}`, e.clientX, e.clientY);
    });
    hit.addEventListener("mouseleave", () => { hideTip(); for (const k of cells) { k.cross.setAttribute("x1", -10); k.cross.setAttribute("x2", -10); } });
  }
  function drawLeads(vals) {
    const node = $("x-leads"), W = node.clientWidth || 360, H = 170, top = 10, bot = 24, left = 34;
    node.textContent = "";
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, height: H, class: "leadsvg" }, node);
    const mx = Math.max(1e-6, ...vals.map(Math.abs)), bw = (W - left) / 12, sy = (v) => top + ((mx - v) / (2 * mx)) * (H - top - bot);
    [mx, 0, -mx].forEach((v) => { el("line", { x1: left, x2: W, y1: sy(v), y2: sy(v), class: v === 0 ? "zero" : "gl" }, svg); el("text", { x: left - 6, y: sy(v) + 4, "text-anchor": "end", class: "ax" }, svg).textContent = v === 0 ? "0" : (v > 0 ? "+" : "−") + Math.abs(v).toFixed(Math.abs(v) < 1 ? 2 : 1); });
    vals.forEach((v, l) => {
      const x = left + l * bw + bw * 0.2, y = Math.min(sy(v), sy(0)), h = Math.max(1, Math.abs(sy(v) - sy(0)));
      const r = el("rect", { x, y, width: bw * 0.6, height: h, rx: 3, fill: v >= 0 ? "rgb(var(--heat-pos))" : "rgb(var(--heat-neg))", class: "bar" }, svg);
      el("text", { x: x + bw * 0.3, y: H - 7, "text-anchor": "middle", class: "ld" }, svg).textContent = LL(X.leads[l]);
      r.addEventListener("mousemove", (e) => showTip(`<div class="t">Lead ${LL(X.leads[l])}</div><div class="r"><span>Contribution to ${esc(X.class_names[S.exp])}</span><b>${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(3)} logit</b></div>`, e.clientX, e.clientY));
      r.addEventListener("mouseleave", hideTip);
    });
  }
  async function renderDiag(j, tk) {
    const e = id(j), y = truth(j), m = S.model, ex = exClasses(j);
    if (!ex.includes(S.exp)) S.exp = ex[0] || null;
    $("x-exp").innerHTML = ex.map((c) => `<option value="${c}"${c === S.exp ? " selected" : ""}>${esc(X.class_names[c])}</option>`).join("");
    $("x-exp").hidden = !ex.length;
    // answers
    const rr = rerecord(S.set, j, S.trust), ans = answers(m, S.set, j, S.trust), p = probs(m, S.set, j), q = X.quality[S.set][j], fl = flat(S.set, j);
    $("x-anscap").textContent = rr ? "trust layer on" : S.trust ? `trust layer on · thresholds for quality “${QN[q - 1] || q}”` : "standard thresholds, calibrated on clean data";
    $("x-verdict").innerHTML = rr
      ? `<div class="xrrbox"><b>Re-record</b><span>Flat lead detected (${esc(fl.map(LL).join(", "))}): an electrode is likely disconnected. No diagnosis is issued for this recording.</span></div>`
      : `<table class="vt"><thead><tr><th>Diagnosis</th><th>Probability</th><th>Answer</th></tr></thead><tbody>${X.classes.map((c, k) => `<tr>
          <td><b>${esc(X.class_names[c])}</b><small>${c} · label: ${y[k] ? "present" : "absent"}</small></td>
          <td class="pb"><span class="bar"><span style="width:${(100 * p[k]).toFixed(1)}%"></span></span><code>${Math.round(100 * p[k])}%</code></td>
          <td class="an">${chip(ans[k])} ${ans[k] === 2 ? "" : right(ans[k], y[k]) ? '<span class="xok">✓</span>' : '<span class="xbad">✕ wrong</span>'}</td></tr>`).join("")}</tbody></table>`;
    $("x-quality").innerHTML = `<div class="qseg">${QN.slice(0, X.n_quality_bins).map((n, b) => `<span class="${b + 1 === q ? "on" : ""}">${n}</span>`).join("")}</div>
      <p class="note">Band ${q} of ${X.n_quality_bins}; each band holds a quarter of the calibration recordings.${fl.length ? ` <span class="xbad">Flat: ${esc(fl.map(LL).join(", "))}.</span>` : ""}</p>`;
    const n = tally(ans, y), wr = X.classes.filter((c, k) => wrong(ans[k], y[k])).map((c) => X.class_names[c]);
    $("x-take").innerHTML = rr ? `<b>${esc(ML[m])}</b> with the trust layer: re-record requested, no diagnosis issued.`
      : `<b>${esc(ML[m])}</b> on ${esc(X.setting_labels[S.set].toLowerCase())}: ${n.right} of 5 answers right${n.unsure ? `, ${n.unsure} unsure` : ""}${n.wrong ? `, ${n.wrong} wrong (${esc(wr.join(", "))})` : ""}.`;
    // signal + attribution (async)
    let sig, att;
    try { [sig, att] = await Promise.all([getSig(e), getAttr(e)]); } catch { if (tk === token) $("x-ecgc").innerHTML = `<p class="empty">Signal file not found.</p>`; return; }
    if (tk !== token) return;
    const item = att && att.find((a) => a.cls === S.exp);
    const ig = S.set === "clean" && item && item.ig[m] ? item.ig[m] : null;
    $("x-ecgcap").textContent = ig ? `shading: evidence for ${X.class_names[S.exp]} (red) or against (blue) · ${ML[m]}` : `as ${ML[m]} received it · ${X.setting_labels[S.set]}`;
    drawEcg(signal(sig, S.set), ig, j);
    const lv = item && item.lead[m];
    if (S.set === "clean" && lv) drawLeads(lv);
    else $("x-leads").innerHTML = `<p class="note">${!ex.length ? "Lead contributions were computed for 197 test ECGs: set Show to “With explanations”."
      : S.set !== "clean" ? "Shown for the clean recording only."
      : `No attribution for ${esc(ML[m])}; available for LightGBM, xResNet1d and the HuBERT-ECG probe.`}</p>`;
  }

  /* ---------- Stress test / Compare ---------- */
  function renderStress(j) {
    const m = S.model, y = truth(j);
    const rows = X.settings.map((s) => ({ attr: `data-s="${s}"`, name: short(s), sub: `quality: ${QN[X.quality[s][j] - 1] || X.quality[s][j]}`, sel: s === S.set,
      rerecord: rerecord(s, j, S.trust), flat: flat(s, j), ans: answers(m, s, j, S.trust), p: probs(m, s, j), title: "Show this condition" }));
    $("x-stress").innerHTML = grid("Condition", rows, j);
    $("x-stcap").textContent = `${ML[m]} · trust layer ${S.trust ? "on" : "off"} · click a row to select it`;
    const base = rows[0].ans.join(""), live = rows.filter((r) => !r.rerecord);
    const same = live.slice(1).filter((r) => r.ans.join("") === base).length;
    const w = live.map((r) => [r, tally(r.ans, y).wrong]), worst = w.reduce((a, b) => (b[1] > a[1] ? b : a), w[0]);
    const nrr = rows.length - live.length;
    $("x-sttake").innerHTML = `Answers match the clean recording in <b>${same}</b> of ${live.length - 1} other conditions. Wrong answers: <b>${w[0][1]}</b> clean, at most <b>${worst[1]}</b>${worst[1] > w[0][1] ? ` (${esc(worst[0].name)})` : ""}.${nrr ? ` Re-record requested in <b>${nrr}</b> conditions.` : ""}`;
  }
  function renderCompare(j) {
    const y = truth(j);
    const rows = X.models.map((m) => ({ m, attr: `data-m="${m}"`, name: ML[m], sub: KIND[m] || "", dot: MC[m], sel: m === S.model,
      rerecord: rerecord(S.set, j, S.trust), flat: flat(S.set, j), ans: answers(m, S.set, j, S.trust), p: probs(m, S.set, j), title: "Select this model" }));
    $("x-compare").innerHTML = grid("Model", rows, j);
    $("x-cmcap").textContent = `${X.setting_labels[S.set]} · trust layer ${S.trust ? "on" : "off"} · click a row to select it`;
    if (rows[0].rerecord) { $("x-cmtake").innerHTML = "Every model defers: the flat-lead guard requests a re-record."; return; }
    const n = rows.map((r) => [r, tally(r.ans, y)]), best = Math.max(...n.map((x) => x[1].right));
    const top = n.filter((x) => x[1].right === best).map((x) => ML[x[0].m]);
    const dis = X.classes.filter((c, k) => new Set(rows.map((r) => r.ans[k])).size > 1).length;
    $("x-cmtake").innerHTML = `Most right answers on this recording: <b>${esc(top.join(", "))}</b> (${best} of 5). The models disagree on <b>${dis}</b> of 5 diagnoses.`;
  }

  /* ---------- render ---------- */
  function segSync() {
    const seg = $("x-tabs");
    seg.querySelectorAll("button").forEach((b) => { const on = b.dataset.v === S.pane; b.classList.toggle("on", on); b.setAttribute("aria-selected", on); });
    const a = seg.querySelector("button.on"), th = seg.querySelector(".thumb");
    if (a && a.offsetWidth) { th.style.width = `${a.offsetWidth}px`; th.style.transform = `translateX(${a.offsetLeft - 3}px)`; }
  }
  function render() {
    if (!X || document.body.dataset.view !== "cases") return;
    const j = S.j, tk = ++token;
    hideTip();
    const age = X.age[j] == null ? "age n/a" : `${X.age[j]} y`, sex = X.sex[j] === 0 ? "male" : "female";
    $("x-sum").innerHTML = `<b>ECG ${id(j)}</b> · ${sex}, ${age} · cardiologist labels: <b>${esc(labels(j).map((c) => X.class_names[c]).join(", ") || "none")}</b>`;
    for (const p of ["diag", "stress", "compare"]) $(`x-p-${p}`).hidden = p !== S.pane;
    segSync();
    if (S.pane === "diag") renderDiag(j, tk);
    else if (S.pane === "stress") renderStress(j);
    else renderCompare(j);
  }
  async function activate() {
    if (document.body.dataset.view !== "cases") return;
    if (!X) {
      if (!loading) loading = fetch("cases/index.json").then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).then((d) => {
        X = d;
        const ex = X.ecg.map((_, j) => j).filter((j) => exClasses(j).length);
        order = ex.concat(X.ecg.map((_, j) => j).filter((j) => !exClasses(j).length));
        S.j = order[0];
        initControls();
      }).catch(() => { $("x-sum").innerHTML = `<span class="empty">Case data not found. Run <code>scripts/93_explorer_data.py</code>.</span>`; });
      await loading;
    }
    render();
  }
  addEventListener("hashchange", () => requestAnimationFrame(activate));
  document.addEventListener("ecg:theme", () => render());
  let rw = 0;
  new ResizeObserver(() => { const w = $("x-ecgc").clientWidth; if (w && Math.abs(w - rw) > 2 && S.pane === "diag") { rw = w; render(); } }).observe($("x-ecgc"));
  addEventListener("resize", () => segSync());
  activate();
}
