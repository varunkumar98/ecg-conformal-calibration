"""Interactive demo: one held-out ECG, four models, with and without the trust layer.

  uv run python app/demo/app.py            # http://127.0.0.1:7860

Everything shown is replayed from cached held-out (test fold) outputs; no model runs here.
"""
from __future__ import annotations

import argparse
import html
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

BG, SURF, GRID, TXT, TXT2, TXT3 = "#0b0d10", "#111419", "#1f242c", "#e8eaed", "#a1a8b3", "#6b7380"
DIV = LinearSegmentedColormap.from_list("div", ["#338ced", "#262b33", "#e76624"])
D = Demo()


def ecg_figure(v, model):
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
        ax.plot(t, x, color=TXT if LEADS[k] not in v.flat_leads else "#eb6263", lw=0.8)
        ax.set_ylim(lo - pad, hi + pad)
        ax.text(0.005, 0.92, LEADS[k], transform=ax.transAxes, color=TXT2, fontsize=8.5, va="top", fontweight="bold")
        if LEADS[k] in v.flat_leads:
            ax.text(0.5, 0.5, "flat: electrode off", transform=ax.transAxes, color="#eb6263", fontsize=8, ha="center", va="center")
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.tick_params(colors=TXT3, labelsize=7.5, length=0)
    for ax in axes[-1]:
        ax.set_xlabel("seconds", color=TXT3, fontsize=8)
    title = "Signal as the model received it"
    if v.attribution is not None:
        title += f"  ·  shading: evidence for {CLASS_NAMES[v.explained_class]} (orange) or against (blue), {MODEL_NAMES[model].split(' (')[0]}"
    fig.suptitle(title, color=TXT2, fontsize=9.5, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.2, w_pad=1.2)
    return fig


def lead_figure(v, model):
    if v.lead_contrib is None:
        return None
    c = v.lead_contrib
    fig, ax = plt.subplots(figsize=(5.2, 3.0), facecolor=SURF)
    ax.set_facecolor(SURF)
    cols = ["#e76624" if x >= 0 else "#338ced" for x in c]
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


CHIP = {"absent": "#338ced", "present": "#e76624", "unsure": "#a1a8b3", "no answer": "#6b7380"}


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


def summary_md(ecg_id):
    i = D.pos[int(ecg_id)]
    sex = "male" if int(D.z["sex"][i]) == 0 else "female"
    age = D.z["age"][i]
    age_s = f"{int(age)} y" if np.isfinite(age) and age < 300 else "age n/a"
    lab = ", ".join(CLASS_NAMES[c] for c in D.labels(i)) or "no diagnostic label"
    return f"**ECG {int(ecg_id)}** · {sex}, {age_s} · cardiologist labels: **{lab}**"


def render(ecg_id, setting, model, trust, explain):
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
    fig = ecg_figure(v, model)
    lf = lead_figure(v, model)
    out = (summary_md(ecg_id), fig, verdict_html(v, bool(trust)), quality_html(v), gr.update(value=lf, visible=lf is not None), note, ex_upd)
    plt.close("all")
    return out


CSS = """
.gradio-container {max-width: 1280px !important; background: #0b0d10 !important;}
#hdr h1 {font-size: 22px; margin: 0;} #hdr p {color: #a1a8b3; margin: 4px 0 0;}
.vt {width: 100%; border-collapse: collapse; font-size: 13.5px; table-layout: auto;}
.vt, .vt tr, .vt th, .vt td {border: 0 !important; background: transparent !important;}
.vt th {text-align: left !important; color: #6b7380; font-weight: 500; font-size: 12px; padding: 6px 8px; border-bottom: 1px solid #1f242c !important;}
.vt td {padding: 9px 8px; border-bottom: 1px solid #1a1f26 !important; vertical-align: middle;}
.vt td small {display: block; color: #6b7380; font-size: 11px;}
.vt .pb {display: flex; align-items: center; gap: 10px; min-width: 120px;}
.vt td:nth-child(3) {white-space: nowrap;}
.vt .bar {flex: 1; height: 6px; background: #1f242c; border-radius: 99px; overflow: hidden;}
.vt .bar span {display: block; height: 100%; background: #9887ef; border-radius: 99px; transition: width .6s;}
.vt code {font-size: 12px; color: #e8eaed; min-width: 36px; text-align: right; background: none;}
.chip {display: inline-block; padding: 2px 10px; border-radius: 99px; font-size: 12px; font-weight: 600;
  color: var(--c); background: color-mix(in srgb, var(--c) 16%, transparent);}
.ok {color: #22c55e; font-weight: 700;} .bad {color: #eb6263; font-weight: 600; font-size: 12px;}
.tr {color: #a1a8b3;}
.nt {color: #6b7380; font-size: 12px; margin: 8px 0 0;}
.rr {border: 1px solid rgba(235,98,99,.45); background: rgba(235,98,99,.08); border-radius: 10px; padding: 14px 16px;}
.rr b {display: block; color: #eb6263; font-size: 18px; letter-spacing: .04em; margin-bottom: 4px;}
.rr span {color: #a1a8b3; font-size: 13px;}
.q .qh {font-weight: 600; margin-bottom: 8px;} .q .qh small {color: #6b7380; font-weight: 400; margin-left: 6px;}
.q .seg {display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px;}
.q .seg span {text-align: center; padding: 6px 0; border-radius: 6px; background: #161a20; color: #6b7380; font-size: 12px;}
.q .seg span.on {background: #e8eaed; color: #0b0d10; font-weight: 700;}
.q p {color: #a1a8b3; font-size: 12.5px; margin: 8px 0 0;}
"""

HELP = """
**How to use.** Pick a held-out test ECG, a recording condition and a model. The table shows the model's probability for each
diagnosis and its answer: **present**, **absent** or **unsure**. Answers are calibrated so that the truth is included in 90% of
cases, including among patients who have the disease. *Unsure* means the evidence does not support either answer at that level.

**Trust layer.** Scores signal quality from the ECG itself, uses thresholds calibrated for that quality level, and asks for a
re-recording when a lead is flat. Try *Electrical noise, 0 dB* with the HuBERT-ECG model, then toggle the trust layer.

**Data.** PTB-XL v1.0.3 test fold (2,158 ECGs never used for training or calibration). All outputs are replayed from the
evaluation run; no model is executed in this demo. Not a medical device.
"""


def build():
    choices = D.choices()
    first = choices[0][1]
    with gr.Blocks(title="ECG diagnosis with calibrated uncertainty", css=CSS,
                   theme=gr.themes.Base(primary_hue="blue", neutral_hue="slate", font=[gr.themes.GoogleFont("Inter"), "sans-serif"]),
                   js="() => { document.body.classList.add('dark'); }") as ui:
        gr.HTML('<div id="hdr"><h1>ECG diagnosis with calibrated uncertainty</h1>'
                '<p>Four models · 12-lead ECG · 5 diagnostic classes · held-out PTB-XL test fold</p></div>')
        with gr.Row():
            ecg = gr.Dropdown(choices, value=first, label="Test ECG", scale=3, filterable=True)
            setting = gr.Dropdown([(setting_label(s), s) for s in D.settings], value="clean", label="Recording condition", scale=2, min_width=230)
            model = gr.Dropdown([(MODEL_NAMES[m], m) for m in D.models], value="resnet1d", label="Model", scale=2, min_width=260)
            trust = gr.Checkbox(value=True, label="Trust layer", scale=1)
        info = gr.Markdown()
        plot = gr.Plot(show_label=False)
        with gr.Row():
            with gr.Column(scale=5):
                verdict = gr.HTML()
            with gr.Column(scale=4):
                quality = gr.HTML()
                explain = gr.Dropdown(label="Explain diagnosis", choices=[], visible=False)
                leads = gr.Plot(show_label=False)
                note = gr.Markdown()
        with gr.Accordion("How to read this", open=False):
            gr.Markdown(HELP)
        ins = [ecg, setting, model, trust, explain]
        outs = [info, plot, verdict, quality, leads, note, explain]
        for c in ins:
            c.input(render, ins, outs)
        ui.load(render, ins, outs)
    return ui


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build().launch(server_name="127.0.0.1", server_port=a.port, share=a.share)
