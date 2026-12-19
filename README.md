# Do ECG Foundation Models Know When They're Wrong?

**Calibrated and conformal 12-lead ECG diagnosis across patient subgroups and signal corruptions**

## Research questions

- **RQ1.** How do a classical model (LightGBM on neurokit2 features), a 1D ResNet trained from scratch, and a frozen ECG foundation model (HuBERT-ECG + linear probe) compare on PTB-XL superclass diagnosis (NORM, MI, STTC, CD, HYP)?
- **RQ2.** Are their probabilities calibrated (ECE, reliability diagrams), and does temperature scaling fix it?
- **RQ3.** Does split conformal prediction keep its coverage guarantee across subgroups (sex, age bins)? If not, does group-conditional (Mondrian) conformal fix it?
- **RQ4.** How do accuracy, calibration and conformal coverage degrade under realistic test-time corruptions (Gaussian noise, baseline wander, a missing lead)?

## Status

| Phase | Content | Status |
|---|---|---|
| 0 | Environment, download, preprocessing, EDA | done |
| 1 | LightGBM baseline | done |
| 2 | 1D ResNet | – |
| 3 | HuBERT-ECG embeddings + linear probe | – |
| 4 | Calibration | – |
| 5 | Conformal + subgroups | – |
| 6 | Corruptions | – |
| 7 | Saliency | – |
| 8 | Gradio demo, paper tables | – |

## Setup

Tested on a MacBook Air M2 (8 GB), macOS 26, Python 3.11.18, torch 2.16.0 (MPS).

```bash
brew install uv awscli libomp   # once (libomp is required by LightGBM on macOS)
uv python install 3.11
uv sync                         # creates .venv from uv.lock (pinned)
```

`requirements.txt` is an export of `uv.lock` for non-uv users (`pip install -r requirements.txt && pip install -e .`).

## Data

PTB-XL v1.0.3 (Wagner et al., 2020; PhysioNet, CC BY 4.0). Only the 100 Hz records (`records100/`) and CSVs are downloaded (~611 MB), from the PhysioNet open-data mirror `s3://physionet-open/ptb-xl/1.0.3/`.

```bash
./scripts/00_download.sh                       # ~6 min, 611 MB
uv run python scripts/01_preprocess.py         # ~1 min: SHA256 check + labels + memmap
uv run pytest -q                               # label mapping, splits, memmap tests
uv run python scripts/02_eda.py                # EDA tables + figures
```

### Preprocessing decisions (`configs/data.yaml`)

- **Labels:** an SCP code maps to its `diagnostic_class` if `scp_statements.diagnostic == 1`, **regardless of likelihood**, exactly as in the official `example_physionet.py` (verified by a test that re-runs the official logic). Multi-label, 5 superclasses.
- **Unlabeled records:** 411 records have no diagnostic superclass. They are kept in `meta.csv` but excluded (`use == False`) from all splits.
- **Splits:** official `strat_fold`: 1–8 train, 9 validation/calibration, 10 test. Folds are patient-disjoint (tested).
- **Signals:** `data/processed/X100_f16.npy`, shape (21799, 12, 1000), float16, raw mV, channels-first, lead order I, II, III, aVR, aVL, aVF, V1–V6. **Not normalized**. Per-lead mean/std are computed on the train folds only (`train_lead_stats.npz`). float16 cast error: RMSE 5e-5 mV, max 0.0075 mV (at |x| ≈ 20 mV).
- **Age:** PTB-XL encodes age > 89 as 300 (HIPAA); 293 records are recoded to 90. Bins are right-open: `<40, 40–59, 60–74, ≥75`.
- **Sex:** `0 = male, 1 = female` (consistent with the published 52/48 split; tested).

### Dataset summary (records used, after dropping unlabeled)

| Split | Records | Patients | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|---|
| train (1–8) | 17,084 | 14,823 | 7,596 | 4,379 | 4,186 | 3,907 | 2,119 |
| val (9) | 2,146 | 1,917 | 955 | 540 | 528 | 495 | 268 |
| test (10) | 2,158 | 1,877 | 963 | 550 | 521 | 496 | 262 |

Source: `results/tables/eda_*.csv`. Figures: `results/figures/eda_*.{pdf,png}`.

## Evaluation protocol (all models)

| Folds | Role |
|---|---|
| 1–7 | training |
| 8 | early stopping / model selection (inner dev); models are then refit on 1–8 where cheap |
| 9 | **calibration only**: temperature scaling and conformal calibration. Never used for training or model selection |
| 10 | test, touched only for final metrics |

Fold 9 is kept out of model selection so that the conformal calibration scores are exchangeable with the test scores given a fixed model. Using fold 9 for early stopping would make the model depend on the calibration data.

Metrics: per-class and macro AUROC/AUPRC and macro Brier score, with **patient-level cluster bootstrap** 95% CIs (1000 resamples). The test fold has repeat ECGs from some patients, so records are not i.i.d.

## Phase 1: LightGBM on handcrafted features

196 features per record (`src/ecgcp/features/handcrafted.py`):
- rhythm/HRV from R-peaks: lead II, falling back to V5, I, V2 if a lead is flat or fails
- Q/S-anchored intervals (PR, QRS, QT, QTc, P and T duration)
- 9 whole-signal statistics per lead
- 6 median-beat morphology features per lead (R, S, Q, ST, T amplitudes, QRS area)

neurokit2's QRS onset/offset markers gave implausible intervals at 100 Hz (median "QRS" 170 ms on normal ECGs), so intervals are anchored on the Q and S peaks and validated against known phenotypes (`scripts/10_validate_intervals.py` → `results/tables/interval_validation.csv`).

```bash
uv run python scripts/10_validate_intervals.py   # ~1 min, interval sanity check
uv run python scripts/11_extract_features.py     # ~3.5 min, 4 processes, ~330 MB RAM
uv run python scripts/12_train_lgbm.py           # ~45 s, ~550 MB RAM
```

Test fold 10 (n = 2,158), 95% patient-bootstrap CI:

| Class | AUROC | AUPRC |
|---|---|---|
| NORM | 0.937 [0.927, 0.947] | 0.914 [0.898, 0.929] |
| MI | 0.920 [0.907, 0.931] | 0.820 [0.788, 0.847] |
| STTC | 0.935 [0.923, 0.946] | 0.812 [0.774, 0.845] |
| CD | 0.892 [0.872, 0.910] | 0.803 [0.770, 0.836] |
| HYP | 0.903 [0.883, 0.921] | 0.664 [0.610, 0.714] |
| **Macro** | **0.917 [0.909, 0.924]** | **0.803 [0.787, 0.819]** |

Macro Brier 0.088 [0.083, 0.093]. Leakage guard: with shuffled training labels, test AUROC is at chance (`tests/test_leakage.py`).

## Repository layout

```
configs/      YAML configs (one per experiment)
src/ecgcp/    data, features, models, calibration, conformal, corruptions, eval, utils
scripts/      one entry point per experiment (numbered by phase)
tests/        pytest
results/      tables/ and figures/ (tracked); runs/ (raw logs, git-ignored)
notebooks/    EDA only
app/          Gradio demo (Phase 8)
data/         raw + processed data (git-ignored)
```

Runs are logged to `results/runs/runs.csv` (config, seed, metrics) and one JSON per run via `ecgcp.utils.common.log_run`. Per-record predictions (logits + probabilities, all models, folds 9 and 10) go to `results/predictions/<model>_<split>.csv`. All later phases read only these files.

## Reproducing tables and figures

| Output | Command |
|---|---|
| `results/tables/eda_*.csv`, `results/figures/eda_*` | `uv run python scripts/02_eda.py` |
| `results/tables/interval_validation.csv` | `uv run python scripts/10_validate_intervals.py` |
| `results/tables/phase1_lgbm_metrics.csv`, `phase1_lgbm_importance.csv`, `results/figures/phase1_lgbm_importance.*` | `uv run python scripts/11_extract_features.py && uv run python scripts/12_train_lgbm.py` |
