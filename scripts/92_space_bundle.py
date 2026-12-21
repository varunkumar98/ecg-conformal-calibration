"""Write a self-contained Hugging Face Space for the demo (app/demo) into an output folder.

  uv run python scripts/92_space_bundle.py --out build/space --n 300

The full set of corrupted test signals is ~940 MB, so the Space ships a subset: every test ECG that has explanations
(197) plus a class-stratified random sample of the rest, with all 19 recording conditions for each. Model outputs
(cache.npz) cover the whole test fold; the demo lists only ECGs whose signals are present.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app/demo"))
from core import select_subset  # noqa: E402

CARD = """---
title: ECG diagnosis with calibrated uncertainty
emoji: 🫀
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.50.0
python_version: "3.11"
app_file: app/demo/app.py
pinned: false
license: cc-by-nc-4.0
short_description: Four ECG models with calibrated, quality-aware answers
---

# ECG diagnosis with calibrated uncertainty

Interactive view of four 12-lead ECG diagnosis models on held-out PTB-XL test recordings
(LightGBM on handcrafted features, xResNet1d trained from scratch, frozen HuBERT-ECG with a linear probe,
and HuBERT-ECG with amplitude features).

- **Diagnose**: one ECG as the model saw it, calibrated answers (present / absent / unsure) for five diagnostic
  classes, signal quality, and the evidence behind a diagnosis.
- **Stress test**: the same ECG and model under 19 recording conditions (noise, baseline wander, a disconnected lead).
- **Compare models**: all four models on the same ECG and condition.

This Space includes {n} of the
2,158 test ECGs. Not a medical device.

Code and full results: {repo}

**Data**: PTB-XL v1.0.3 (Wagner et al., 2020), CC BY 4.0. **Model**: HuBERT-ECG (Coppola et al., 2024), CC BY-NC 4.0,
so this Space is for non-commercial use.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "build/space")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--repo", default="https://github.com/varunkumar98/ecg-conformal-calibration")
    a = ap.parse_args()
    out = a.out
    if out.exists():
        shutil.rmtree(out)

    z = np.load(ROOT / "data/processed/demo/cache.npz")
    ids, Y = z["ecg_id"], z["Y"]
    explained = list(dict.fromkeys(int(e) for e in pd.read_csv(ROOT / "data/processed/attr/pairs.csv").ecg_id))
    sub_pos = select_subset(ids, Y, explained, a.n)
    sub_ids = ids[sub_pos]

    sig = out / "data/processed/demo/signals"
    sig.mkdir(parents=True)
    np.save(sig / "ids.npy", sub_ids)
    for s in z["settings"]:
        X = np.load(ROOT / f"data/processed/corrupted/{s}.npy", mmap_mode="r")
        np.save(sig / f"{s}.npy", np.ascontiguousarray(X[sub_pos]))
    shutil.copy(ROOT / "data/processed/demo/cache.npz", out / "data/processed/demo/cache.npz")
    (out / "data/processed/attr").mkdir(parents=True)
    for f in ("pairs.csv", "resnet1d_ig.npz", "hubert_ig.npz", "lgbm_shap.npz"):
        shutil.copy(ROOT / "data/processed/attr" / f, out / "data/processed/attr" / f)
    (out / "app/demo").mkdir(parents=True)
    for f in ("app.py", "core.py"):
        shutil.copy(ROOT / "app/demo" / f, out / "app/demo" / f)
    (out / "requirements.txt").write_text("gradio==5.50.0\nnumpy==2.4.6\npandas==2.3.3\nmatplotlib==3.11.2\n")
    (out / "README.md").write_text(CARD.format(n=len(sub_ids), repo=a.repo))
    (out / ".gitattributes").write_text("*.npy filter=lfs diff=lfs merge=lfs -text\n*.npz filter=lfs diff=lfs merge=lfs -text\n")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"{len(sub_ids)} ECGs ({len(explained)} explained) -> {out}  {size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
