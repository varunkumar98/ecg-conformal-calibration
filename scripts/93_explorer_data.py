"""Static data for the dashboard's Case explorer (the browser version of app/demo).

  uv run python scripts/93_explorer_data.py          # -> data/processed/demo/explorer/  (~55 MB)

Same 299 test ECGs as the hosted demo bundle (core.select_subset). Everything is read through app/demo/core.Demo,
so the explorer shows exactly what the Gradio demo shows.

  index.json        ids, demographics, labels, and for every model x condition: probabilities (x10000) and the
                    standard / trust-layer answers (one digit per class: 0 absent, 1 present, 2 unsure, 3 no answer),
                    plus quality band, re-record flag and flat leads per condition
  sig/<id>.bin      int16 microvolts, [7 stored conditions, 12 leads, 1000 samples]. The 12 lead-off conditions are
                    not stored: they equal the clean signal with that lead set to 0 (checked here for every ECG)
  attr/<id>.json    for explained ECGs: Integrated Gradients shading (smoothed as in the demo, 250 points per lead,
                    -100..100) and signed per-lead contributions for each model
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app/demo"))
from core import CLASS_NAMES, LEADS, MODEL_NAMES, Demo, select_subset, setting_label  # noqa: E402

OUT = ROOT / "data/processed/demo/explorer"
STORED = ["clean", "noise_snr20", "noise_snr10", "noise_snr5", "noise_snr0", "wander_0.5mV", "wander_1mV"]


def shading(attr: np.ndarray) -> list[list[int]]:
    """The demo's display transform: 0.09 s moving average, scaled by the 99th percentile, then 4-sample means."""
    sm = np.stack([np.convolve(a, np.ones(9) / 9, mode="same") for a in attr.astype(np.float64)])
    sm = np.clip(sm / (np.quantile(np.abs(sm), 0.99) + 1e-12), -1, 1)
    sm = sm.reshape(12, -1, 4).mean(-1)
    return np.round(sm * 100).astype(int).tolist()


def main():
    D = Demo()
    explained = list(dict.fromkeys(int(e) for e in D.pairs.ecg_id))
    pos = select_subset(D.ecg_ids, D.z["Y"], explained)
    ids = [int(D.ecg_ids[i]) for i in pos]
    lead_off = [s for s in D.settings if s.startswith("zero_")]
    assert set(STORED) | set(lead_off) == set(D.settings)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "sig").mkdir(parents=True)
    (OUT / "attr").mkdir()

    flat = {s: {} for s in D.settings}
    peak = 0.0
    for e, i in zip(ids, pos):
        clean = D.signal("clean", i)
        for s in lead_off:                      # lead-off = clean with one lead zeroed: verify, then don't store
            k = [l.upper() for l in LEADS].index(s[5:].upper())
            x = D.signal(s, i)
            assert np.array_equal(np.delete(x, k, 0), np.delete(clean, k, 0)) and not x[k].any(), (e, s)
        stack = np.stack([D.signal(s, i) for s in STORED])
        peak = max(peak, float(np.abs(stack).max()))
        np.clip(np.round(stack * 1000), -32767, 32767).astype("<i2").tofile(OUT / "sig" / f"{e}.bin")
        for s in D.settings:
            v = D.view(e, s, "resnet1d", True)
            if v.flat_leads:
                flat[s][str(e)] = v.flat_leads

        ex = D.explainable_classes(e)
        if ex:
            items = []
            for c in ex:
                it = {"cls": c, "ig": {}, "lead": {}}
                for m in D.models:
                    v = D.view(e, "clean", m, True, explain=c)
                    if v.attribution is not None:
                        it["ig"][m] = shading(v.attribution)
                    if v.lead_contrib is not None:
                        it["lead"][m] = [round(float(x), 4) for x in v.lead_contrib]
                items.append(it)
            (OUT / "attr" / f"{e}.json").write_text(json.dumps(items, separators=(",", ":")))

    z = D.z
    idx = {
        "n_test": int(len(D.ecg_ids)),
        "classes": D.classes, "class_names": CLASS_NAMES, "models": D.models, "model_names": MODEL_NAMES,
        "settings": D.settings, "setting_labels": {s: setting_label(s) for s in D.settings},
        "leads": LEADS, "stored": STORED, "scale_uv": 1, "samples": 1000, "fs": 100, "n_quality_bins": len(D.cuts) + 1,
        "ecg": ids,
        "age": [None if not np.isfinite(z["age"][i]) or z["age"][i] >= 300 else int(z["age"][i]) for i in pos],
        "sex": [int(z["sex"][i]) for i in pos],                          # 0 male, 1 female (PTB-XL coding)
        "y": ["".join(str(int(v)) for v in z["Y"][i]) for i in pos],
        "explained": {str(e): D.explainable_classes(e) for e in ids if D.explainable_classes(e)},
        "quality": {s: [int(np.digitize(z[f"q/{s}"][i], D.cuts)) + 1 for i in pos] for s in D.settings},
        "rerecord": {s: "".join("1" if z[f"abstain/{s}"][i] else "0" for i in pos) for s in D.settings},
        "flat": flat,
        "prob": {m: {s: [int(round(10000 * float(p))) for i in pos for p in z[f"{m}/{s}/prob"][i]] for s in D.settings} for m in D.models},
        "answer": {m: {s: {k: "".join("".join(str(int(a)) for a in z[f"{m}/{s}/{k}"][i]) for i in pos) for k in ("std", "trust")}
                       for s in D.settings} for m in D.models},
    }
    (OUT / "index.json").write_text(json.dumps(idx, separators=(",", ":")))
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"{len(ids)} ECGs ({len(idx['explained'])} explained), peak |signal| {peak:.1f} mV -> {OUT}  {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
