"""Interactive demo: one held-out ECG, four models, with and without the trust layer.

  uv run python app/demo/app.py            # http://127.0.0.1:7860

Everything shown is replayed from cached held-out (test fold) outputs; no model runs here.
"""
from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from core import ANSWERS, CLASS_NAMES, LEADS, MODEL_NAMES, Demo, setting_label  # noqa: E402

# Theme steps match the dashboard (validated light / dark reference palette).
PAL = {
    "light": dict(surf="#ffffff", grid="#edf0f4", txt="#1a1d23", txt2="#4f5866", txt3="#858d99", neg="#257de0", pos="#ec4647", mid="#f4f6f9", bad="#dc3c3d"),
    "dark": dict(surf="#171a20", grid="#242830", txt="#e8eaed", txt2="#a6adb8", txt3="#6f7782", neg="#338ced", pos="#eb6263", mid="#262b33", bad="#eb6263"),
}
D = Demo()


def ecg_figure(v, model, theme="light"):
    P = PAL[theme]
    SURF, GRID, TXT, TXT2, TXT3 = P["surf"], P["grid"], P["txt"], P["txt2"], P["txt3"]
    DIV = LinearSegmentedColormap.from_list("div", [P["neg"], P["mid"], P["pos"]])
    fs, T = 100, v.signal.shape[1]
    t = np.arange(T) / fs
    fig, axes = plt.subplots(6, 2, figsize=(11, 6.6), sharex=True, facecolor=SURF)
    order = [0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11]          # limb leads left, chest leads right
    sm = None
    if v.attribution is not None:                            # 0.09 s moving average, scaled by the 99th percentile
        sm = np.stack([np.convolve(a, np.ones(9) / 9, mode="same") for a in v.attribution])
        sm = sm / (np.quantile(np.abs(sm), 0.99) + 1e-12)
    for ax, k in zip(axes.flat, order):
        ax.set_facecolor(SURF)
        x = v.signal[k]
        lo, hi = float(x.min()), float(x.max())
        pad = max(0.25, (hi - lo) * 0.12)
        if sm is not None:
            ax.imshow(sm[k][None, :], aspect="auto", cmap=DIV, vmin=-1, vmax=1,
                      extent=(0, T / fs, lo - pad, hi + pad), alpha=0.9, interpolation="bilinear")
        ax.plot(t, x, color=TXT if LEADS[k] not in v.flat_leads else P["bad"], lw=0.8)
        ax.set_ylim(lo - pad, hi + pad)
        ax.text(0.005, 0.92, LEADS[k], transform=ax.transAxes, color=TXT2, fontsize=8.5, va="top", fontweight="bold")
        if LEADS[k] in v.flat_leads:
            ax.text(0.5, 0.5, "flat: electrode off", transform=ax.transAxes, color=P["bad"], fontsize=8, ha="center", va="center")
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.tick_params(colors=TXT3, labelsize=7.5, length=0)
    for ax in axes[-1]:
        ax.set_xlabel("seconds", color=TXT3, fontsize=8)
    title = "Signal as the model received it"
    if v.attribution is not None:
        title += f"  ·  shading: evidence for {CLASS_NAMES[v.explained_class]} (red) or against (blue), {MODEL_NAMES[model].split(' (')[0]}"
    fig.suptitle(title, color=TXT2, fontsize=9.5, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.2, w_pad=1.2)
    return fig


def lead_figure(v, model, theme="light"):
    if v.lead_contrib is None:
        return None
    P = PAL[theme]
    SURF, GRID, TXT2, TXT3 = P["surf"], P["grid"], P["txt2"], P["txt3"]
    c = v.lead_contrib
    fig, ax = plt.subplots(figsize=(5.2, 3.0), facecolor=SURF)
    ax.set_facecolor(SURF)
    cols = [P["pos"] if x >= 0 else P["neg"] for x in c]
    ax.bar(range(12), c, color=cols, width=0.62)
    ax.axhline(0, color=TXT3, lw=0.8)
    ax.set_xticks(range(12), LEADS, color=TXT2, fontsize=8)
    ax.tick_params(axis="y", colors=TXT3, labelsize=7.5)
    ax.set_ylabel("contribution to score (logit)", color=TXT3, fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_title(f"Lead contributions to {CLASS_NAMES[v.explained_class]}", color=TXT2, fontsize=9, loc="left")
    fig.tight_layout()
    return fig


CHIP = {"absent": "var(--x-neg)", "present": "var(--x-pos)", "unsure": "var(--x-txt3)", "no answer": "var(--x-txt3)"}


def verdict_html(v, trust):
    if v.rerecord:
        return (f'<div class="rr"><b>RE-RECORD</b><span>Flat lead detected ({", ".join(v.flat_leads)}): an electrode is likely '
                f'disconnected. No diagnosis is issued for this recording.</span></div>')
    rows = []
    for k, c in enumerate(D.classes):
        a = ANSWERS[int(v.answers[k])]
        p = float(v.probs[k])
        ok = (a == "unsure") or (a == "present" and v.truth[k] == 1) or (a == "absent" and v.truth[k] == 0)
        mark = "" if a == "unsure" else ('<span class="ok">✓</span>' if ok else '<span class="bad">✕ wrong</span>')
        rows.append(f"""<tr><td><b>{html.escape(CLASS_NAMES[c])}</b><small>{c} · label: {"present" if v.truth[k] else "absent"}</small></td>
          <td class="pb"><span class="bar"><span style="width:{100 * p:.1f}%"></span></span><code>{100 * p:.0f}%</code></td>
          <td><span class="chip" style="--c:{CHIP[a]}">{a}</span> {mark}</td></tr>""")
    note = ("Answers use the trust layer: thresholds calibrated for this signal-quality level."
            if trust else "Answers use standard thresholds calibrated on clean recordings.")
    return (f'<table class="vt"><thead><tr><th>Diagnosis</th><th>Probability</th><th>Answer</th></tr></thead><tbody>{"".join(rows)}</tbody></table><p class="nt">{note} On average an answer includes the truth for at least 90% of patients, including those who have the disease; “unsure” keeps both possibilities.</p>')


def quality_html(v):
    names = ["Good", "Fair", "Poor", "Very poor"] if v.n_bins == 4 else [str(b) for b in range(1, v.n_bins + 1)]
    segs = "".join(f'<span class="{"on" if b + 1 == v.quality_bin else ""}">{n}</span>' for b, n in enumerate(names))
    flat = f'<p class="bad">Flat leads: {", ".join(v.flat_leads)}</p>' if v.flat_leads else ""
    return (f'<div class="q"><div class="qh">Signal quality <small>estimated from the ECG alone</small></div>'
            f'<div class="seg">{segs}</div><p>Quality score {v.quality:+.2f} (higher = worse). '
            f'Band {v.quality_bin} of {v.n_bins}, each band holding a quarter of the calibration recordings.</p>{flat}</div>')


SHORT = {"clean": "Clean", "noise_snr20": "Noise 20 dB", "noise_snr10": "Noise 10 dB", "noise_snr5": "Noise 5 dB",
         "noise_snr0": "Noise 0 dB", "wander_0.5mV": "Wander 0.5 mV", "wander_1mV": "Wander 1 mV"}
QNAMES = ["Good", "Fair", "Poor", "Very poor"]
MODEL_SHORT = {"lgbm": ("LightGBM", "handcrafted ECG features"), "resnet1d": ("xResNet1d", "trained from scratch"),
               "hubert": ("HuBERT-ECG", "frozen, linear probe"), "hubert_amp": ("HuBERT-ECG + amplitudes", "frozen, linear probe")}


def short_setting(s):
    return SHORT.get(s, f"Lead {s[5:].replace('AV', 'aV')} off")


def cell(a, p, truth):
    a = ANSWERS[int(a)]
    wrong = (a == "present" and truth == 0) or (a == "absent" and truth == 1)
    return (f'<td><span class="chip{" wr" if wrong else ""}" style="--c:{CHIP[a]}">{a}</span>'
            f'<small>{100 * float(p):.0f}%{" · wrong" if wrong else ""}</small></td>')


def tally(answers, truth):
    n = {"right": 0, "unsure": 0, "wrong": 0}
    for a, y in zip(answers, truth):
        a = ANSWERS[int(a)]
        n["unsure" if a == "unsure" else "right" if (a == "present") == bool(y) else "wrong"] += 1
    return (f'<td class="tl"><b>{n["right"]}</b>/5 right' + (f' · {n["unsure"]} unsure' if n["unsure"] else "")
            + (f' · <span class="bad">{n["wrong"]} wrong</span>' if n["wrong"] else "") + "</td>")


def grid_head(first, truth):
    th = "".join(f'<th>{CLASS_NAMES[c]}<small>label: {"present" if truth[k] else "absent"}</small></th>'
                 for k, c in enumerate(D.classes))
    return f'<thead><tr><th>{first}</th>{th}<th>Result</th></tr></thead>'


def stress_html(ecg_id, setting, model, trust):
    truth = D.z["Y"][D.pos[int(ecg_id)]]
    rows = []
    for s in D.settings:
        r = D.answers(ecg_id, s, model, trust)
        q = f'<small>quality: {QNAMES[r["quality_bin"] - 1] if len(D.cuts) == 3 else r["quality_bin"]}</small>'
        lead = f'<td><b>{short_setting(s)}</b>{q}</td>'
        if r["rerecord"]:
            body = '<td colspan="5" class="rrc">Re-record requested: flat lead, no diagnosis issued</td><td class="tl">—</td>'
        else:
            body = "".join(cell(a, p, y) for a, p, y in zip(r["answers"], r["probs"], truth)) + tally(r["answers"], truth)
        rows.append(f'<tr class="{"sel" if s == setting else ""}">{lead}{body}</tr>')
    cap = (f'How <b>{html.escape(MODEL_NAMES[model])}</b> answers for this ECG under every recording condition, '
           f'trust layer <b>{"on" if trust else "off"}</b>. The highlighted row is the condition selected above.')
    return f'<p class="cap">{cap}</p><div class="gx-wrap"><table class="gx">{grid_head("Condition", truth)}<tbody>{"".join(rows)}</tbody></table></div>'


def compare_html(ecg_id, setting, model, trust):
    truth = D.z["Y"][D.pos[int(ecg_id)]]
    rows = []
    for m in D.models:
        r = D.answers(ecg_id, setting, m, trust)
        name, sub = MODEL_SHORT.get(m, (MODEL_NAMES[m], ""))
        lead = f'<td><b>{html.escape(name)}</b><small>{html.escape(sub)}</small></td>'
        if r["rerecord"]:
            body = '<td colspan="5" class="rrc">Re-record requested: flat lead, no diagnosis issued</td><td class="tl">—</td>'
        else:
            body = "".join(cell(a, p, y) for a, p, y in zip(r["answers"], r["probs"], truth)) + tally(r["answers"], truth)
        rows.append(f'<tr class="{"sel" if m == model else ""}">{lead}{body}</tr>')
    cap = (f'All four models on this ECG, <b>{html.escape(setting_label(setting))}</b>, trust layer <b>{"on" if trust else "off"}</b>. '
           f'The highlighted row is the model selected above.')
    return f'<p class="cap">{cap}</p><div class="gx-wrap"><table class="gx">{grid_head("Model", truth)}<tbody>{"".join(rows)}</tbody></table></div>'


def summary_md(ecg_id):
    i = D.pos[int(ecg_id)]
    sex = "male" if int(D.z["sex"][i]) == 0 else "female"
    age = D.z["age"][i]
    age_s = f"{int(age)} y" if np.isfinite(age) and age < 300 else "age n/a"
    lab = ", ".join(CLASS_NAMES[c] for c in D.labels(i)) or "no diagnostic label"
    return f"**ECG {int(ecg_id)}** · {sex}, {age_s} · cardiologist labels: **{lab}**"


def render(ecg_id, setting, model, trust, explain, theme="Light"):
    theme = "dark" if str(theme).lower() == "dark" else "light"
    ecg_id = int(ecg_id)
    opts = D.explainable_classes(ecg_id)
    explain = explain if explain in opts else (opts[0] if opts else None)
    v = D.view(ecg_id, setting, model, bool(trust), explain)
    note = ""
    if v.attribution is None and v.lead_contrib is None:
        note = ("Explanations were computed for 197 clean test ECGs (marked “explained”) on the clean recording."
                if setting == "clean" else "Explanations are shown for the clean recording only.")
    elif v.attribution is None:
        note = "LightGBM works on extracted ECG features, so its evidence is shown per lead, not over time."
    ex_upd = gr.update(choices=[(CLASS_NAMES[c], c) for c in opts], value=explain, visible=bool(opts) and setting == "clean")
    fig = ecg_figure(v, model, theme)
    lf = lead_figure(v, model, theme)
    out = (summary_md(ecg_id), fig, verdict_html(v, bool(trust)), quality_html(v), gr.update(value=lf, visible=lf is not None), note, ex_upd,
           stress_html(ecg_id, setting, model, bool(trust)), compare_html(ecg_id, setting, model, bool(trust)))
    plt.close("all")
    return out


CSS = """
:root, .gradio-container {--x-surf:#ffffff; --x-surf2:#f4f6f9; --x-line:#edf0f4; --x-txt:#1a1d23; --x-txt2:#4f5866; --x-txt3:#858d99;
  --x-neg:#257de0; --x-pos:#dc3c3d; --x-acc:#257de0; --x-good:#0a8a1f; --x-bad:#dc3c3d;}
.dark, .dark .gradio-container {--x-surf:#171a20; --x-surf2:#1d2128; --x-line:#242830; --x-txt:#e8eaed; --x-txt2:#a6adb8; --x-txt3:#6f7782;
  --x-neg:#338ced; --x-pos:#eb6263; --x-acc:#338ced; --x-good:#3ccf55; --x-bad:#eb6263;}
.gradio-container {max-width: 1280px !important;}
#hdr {display: flex; align-items: center; gap: 14px; padding: 4px 2px 2px;}
#hdr .lg {width: 44px; height: 44px; border-radius: 14px; display: grid; place-items: center; color: #fff; flex: none;
  background: linear-gradient(135deg, #2a6fd0, #10a58a); box-shadow: 0 6px 18px rgba(37,125,224,.25);}
#hdr .lg svg {width: 26px; height: 16px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round;}
#hdr h1 {font-size: 20px; font-weight: 650; letter-spacing: -.015em; margin: 0; color: var(--x-txt);}
#hdr p {color: var(--x-txt3); margin: 2px 0 0; font-size: 13px;}
#top {align-items: center;}
#theme {max-width: 220px; margin-left: auto;}
#theme .wrap {justify-content: flex-end; flex-direction: row; flex-wrap: nowrap; gap: 6px;}
.vt {width: 100%; border-collapse: collapse; font-size: 13.5px; table-layout: auto; color: var(--x-txt);}
.vt, .vt tr, .vt th, .vt td {border: 0 !important; background: transparent !important;}
.vt th {text-align: left !important; color: var(--x-txt3); font-weight: 500; font-size: 12px; padding: 6px 8px; border-bottom: 1px solid var(--x-line) !important;}
.vt td {padding: 10px 8px; border-bottom: 1px solid var(--x-line) !important; vertical-align: middle;}
.vt tbody tr:last-child td {border-bottom: 0 !important;}
.vt td small {display: block; color: var(--x-txt3); font-size: 11px;}
.vt .pb {display: flex; align-items: center; gap: 10px; min-width: 120px;}
.vt td:nth-child(3) {white-space: nowrap;}
.vt .bar {flex: 1; height: 8px; background: var(--x-surf2); border-radius: 99px; overflow: hidden;}
.vt .bar span {display: block; height: 100%; background: var(--x-acc); border-radius: 99px; transition: width .6s;}
.vt code {font-size: 12px; color: var(--x-txt); min-width: 36px; text-align: right; background: none;}
.chip {display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 99px; font-size: 12px; font-weight: 600;
  color: var(--x-txt); background: color-mix(in srgb, var(--c) 14%, transparent);}
.chip::before {content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--c);}
.ok {color: var(--x-good); font-weight: 700;} .bad {color: var(--x-bad); font-weight: 600; font-size: 12px;}
.nt {color: var(--x-txt3); font-size: 12px; margin: 10px 0 0;}
.rr {background: color-mix(in srgb, var(--x-bad) 9%, transparent); border-radius: 16px; padding: 16px 18px;}
.rr b {display: block; color: var(--x-bad); font-size: 17px; letter-spacing: .04em; margin-bottom: 4px;}
.rr span {color: var(--x-txt2); font-size: 13px;}
.q {color: var(--x-txt);}
.q .qh {font-weight: 600; margin-bottom: 10px;} .q .qh small {color: var(--x-txt3); font-weight: 400; margin-left: 6px;}
.q .seg {display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; padding: 3px; border-radius: 12px; background: var(--x-surf2);}
.q .seg span {text-align: center; padding: 6px 0; border-radius: 9px; color: var(--x-txt3); font-size: 12px; font-weight: 500;}
.q .seg span.on {background: var(--x-surf); color: var(--x-txt); font-weight: 650; box-shadow: 0 1px 3px rgba(16,24,40,.12);}
.q p {color: var(--x-txt2); font-size: 12.5px; margin: 10px 0 0;}
#ctl {background: var(--x-surf) !important; border: 1px solid var(--x-line) !important; border-radius: 20px !important; padding: 6px 8px !important; gap: 0 !important;}
#ctl .form, #ctl .block {border: 0 !important; box-shadow: none !important; background: transparent !important;}
#ctl > .row + .row {border-top: 1px solid var(--x-line);}
#nav {align-items: flex-end;} #nav > div:has(#navb) {justify-content: flex-end; align-self: stretch;}
#navb {flex-wrap: nowrap !important; gap: 6px; align-self: flex-end; padding-bottom: 2px;}
#navb button {height: 40px; border-radius: 12px !important; font-weight: 600; font-size: 13px; white-space: nowrap;
  background: var(--x-surf2) !important; border: 1px solid var(--x-line) !important; color: var(--x-txt) !important; box-shadow: none !important;}
#navb button:hover {border-color: var(--x-acc) !important; color: var(--x-acc) !important;}
#tabs > .tab-wrapper, #tabs .tab-container {border-bottom: 1px solid var(--x-line);}
#tabs button[role="tab"] {font-size: 14px; font-weight: 600; padding: 10px 16px;}
.cap {color: var(--x-txt2); font-size: 13px; margin: 2px 2px 12px;}
.gx-wrap {overflow-x: auto;}
.gx {width: 100%; border-collapse: separate; border-spacing: 0; font-size: 13px; color: var(--x-txt); min-width: 760px;}
.gx, .gx tr, .gx th, .gx td {border: 0 !important; background: transparent;}
.gx th {text-align: left !important; color: var(--x-txt2); font-weight: 600; font-size: 12px; padding: 8px 8px; border-bottom: 1px solid var(--x-line) !important; vertical-align: bottom;}
.gx th small, .gx td small {display: block; color: var(--x-txt3); font-weight: 400; font-size: 11px; margin-top: 3px;}
.gx td {padding: 8px 8px; border-bottom: 1px solid var(--x-line) !important; vertical-align: middle; white-space: nowrap;}
.gx tbody tr:last-child td {border-bottom: 0 !important;}
.gx tr.sel td {background: color-mix(in srgb, var(--x-acc) 9%, transparent) !important;}
.gx tr.sel td:first-child {box-shadow: inset 3px 0 0 var(--x-acc); border-radius: 10px 0 0 10px;}
.gx tr.sel td:last-child {border-radius: 0 10px 10px 0;}
.gx .chip.wr {outline: 1.5px solid var(--x-bad); outline-offset: 1px;}
.gx .tl {color: var(--x-txt2); font-size: 12.5px;} .gx .tl b {color: var(--x-txt); font-size: 14px;}
.gx .rrc {color: var(--x-bad); font-weight: 600; font-size: 12.5px;}
"""

HELP = """
**Diagnose** · one ECG as the selected model saw it, its answer for each diagnosis, signal quality and, for 197 ECGs, the
evidence behind a diagnosis. **Stress test** · the same ECG and model under all 19 recording conditions. **Compare models** ·
all four models on the same ECG and condition. Use *Show* to narrow the list to one diagnosis, and Previous / Next / Random to browse.

Pick a held-out test ECG, a recording condition and a model. The table shows the model's probability for each
diagnosis and its answer: **present**, **absent** or **unsure**. Answers are calibrated so that the truth is included in 90% of
cases, including among patients who have the disease. *Unsure* means the evidence does not support either answer at that level.

**Trust layer** · scores signal quality from the ECG itself, uses thresholds calibrated for that quality level, and asks for a
re-recording when a lead is flat. Try *Electrical noise, 0 dB* with the HuBERT-ECG model, then toggle the trust layer.

**Data** · PTB-XL v1.0.3 test fold (2,158 ECGs never used for training or calibration). Not a medical device.
"""


THEME = gr.themes.Base(primary_hue="blue", neutral_hue="slate", radius_size="lg",
                       font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"]).set(
    body_background_fill="#f2f4f7", body_background_fill_dark="#0e1014",
    block_background_fill="#ffffff", block_background_fill_dark="#171a20",
    block_border_width="1px", block_border_color="rgba(16,24,40,.08)", block_border_color_dark="rgba(255,255,255,.07)",
    block_radius="20px", block_shadow="0 1px 2px rgba(16,24,40,.05), 0 1px 3px rgba(16,24,40,.05)", block_shadow_dark="none",
    block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
    panel_background_fill="#ffffff", panel_background_fill_dark="#171a20", panel_border_width="1px",
    input_background_fill="#ffffff", input_background_fill_dark="#1d2128",
    input_border_color="rgba(16,24,40,.14)", input_border_color_dark="rgba(255,255,255,.13)", input_radius="12px",
    background_fill_secondary="#f4f6f9", background_fill_secondary_dark="#1d2128",
    border_color_primary="rgba(16,24,40,.08)", border_color_primary_dark="rgba(255,255,255,.07)",
    body_text_color="#1a1d23", body_text_color_dark="#e8eaed",
    body_text_color_subdued="#858d99", body_text_color_subdued_dark="#6f7782",
    checkbox_label_background_fill_selected="#e3eefc", checkbox_label_background_fill_selected_dark="#1e2f47",
)


def _ids(show):
    return [e for _, e in D.choices(show)]


def pick_filter(show):
    ch = D.choices(show)
    return gr.update(choices=ch, value=ch[0][1] if ch else None)


def step(show, ecg_id, d):
    ids = _ids(show)
    k = ids.index(int(ecg_id)) if int(ecg_id) in ids else -d
    return ids[(k + d) % len(ids)]


def pick_random(show, ecg_id):
    ids = [e for e in _ids(show) if e != int(ecg_id)] or _ids(show)
    return int(np.random.default_rng().choice(ids))


def build():
    choices = D.choices()
    first = choices[0][1]
    with gr.Blocks(title="ECG diagnosis with calibrated uncertainty", css=CSS, theme=THEME,
                   js="() => { document.body.classList.remove('dark'); }") as ui:
        with gr.Row(elem_id="top"):
            with gr.Column(scale=4):
                gr.HTML('<div id="hdr"><div class="lg"><svg viewBox="0 0 32 20"><path d="M1 11h7l2-5 3 11 3-15 3 12 2-3h10"/></svg></div>'
                        '<div><h1>ECG diagnosis with calibrated uncertainty</h1>'
                        '<p>Four models · 12-lead ECG · 5 diagnostic classes · held-out PTB-XL test fold</p></div></div>')
            theme = gr.Radio(["Light", "Dark"], value="Light", show_label=False, container=False, elem_id="theme", scale=1, min_width=160)
        show_opts = [("All test ECGs", "all"), ("With explanations", "explained")] + [(CLASS_NAMES[c], c) for c in D.classes]
        with gr.Column(variant="panel", elem_id="ctl"):
            with gr.Row(elem_id="nav"):
                show = gr.Dropdown(show_opts, value="all", label="Show", scale=2, min_width=170)
                ecg = gr.Dropdown(choices, value=first, label="Test ECG", scale=5, min_width=260, filterable=True)
                with gr.Column(scale=3, min_width=270), gr.Row(elem_id="navb"):
                    prev = gr.Button("‹ Previous", size="sm", min_width=0)
                    nxt = gr.Button("Next ›", size="sm", min_width=0)
                    rnd = gr.Button("Random", size="sm", min_width=0)
            with gr.Row():
                setting = gr.Dropdown([(setting_label(s), s) for s in D.settings], value="clean", label="Recording condition", scale=2, min_width=230)
                model = gr.Dropdown([(MODEL_NAMES[m], m) for m in D.models], value="resnet1d", label="Model", scale=2, min_width=260)
                trust = gr.Checkbox(value=True, label="Trust layer", scale=1)
        info = gr.Markdown()
        with gr.Tabs(elem_id="tabs"):
            with gr.Tab("Diagnose"):
                plot = gr.Plot(show_label=False)
                with gr.Row():
                    with gr.Column(scale=5, variant="panel"):
                        verdict = gr.HTML()
                    with gr.Column(scale=4, variant="panel"):
                        quality = gr.HTML()
                        explain = gr.Dropdown(label="Explain diagnosis", choices=[], visible=False)
                        leads = gr.Plot(show_label=False)
                        note = gr.Markdown()
            with gr.Tab("Stress test"):
                stress = gr.HTML()
            with gr.Tab("Compare models"):
                compare = gr.HTML()
        with gr.Accordion("About this demo", open=False):
            gr.Markdown(HELP)
        ins = [ecg, setting, model, trust, explain, theme]
        outs = [info, plot, verdict, quality, leads, note, explain, stress, compare]
        for c in ins[:-1]:
            c.input(render, ins, outs)
        show.input(pick_filter, show, ecg).then(render, ins, outs)
        prev.click(lambda f, e: step(f, e, -1), [show, ecg], ecg).then(render, ins, outs)
        nxt.click(lambda f, e: step(f, e, +1), [show, ecg], ecg).then(render, ins, outs)
        rnd.click(pick_random, [show, ecg], ecg).then(render, ins, outs)
        theme.change(None, theme, None, js="(t) => { document.body.classList.toggle('dark', t === 'Dark'); return t; }")
        theme.change(render, ins, outs)
        ui.load(render, ins, outs)
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build().launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=a.port, share=a.share, show_api=False)
