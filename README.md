# Do ECG Foundation Models Know When They're Wrong?

A frozen ECG foundation model (HuBERT-ECG) against LightGBM and a 1D ResNet on 21,799 PTB-XL ECGs: accuracy, calibration, conformal coverage and robustness to noise.

**Live dashboard:** https://varunkumar98.github.io/ecg-conformal-calibration/

| Model | Macro AUROC | Coverage at 0 dB noise |
|---|---|---|
| LightGBM | **0.917** | **0.869** |
| 1D ResNet | 0.912 | 0.838 |
| HuBERT-ECG probe | 0.890 | 0.777 |

- The foundation model is the least accurate, and under heavy noise it is confidently wrong.
- Every model is about 2× worse calibrated for patients aged 75+.
- A signal-quality trust layer recovers up to 18 points of coverage and flags every disconnected electrode.

```bash
uv sync
./scripts/00_download.sh
uv run python scripts/01_preprocess.py
uv run pytest -q
```

Methods and full results: [docs/methods.md](docs/methods.md). Data: PTB-XL v1.0.3 (PhysioNet, CC BY 4.0).
