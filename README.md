# Do ECG Foundation Models Know When They're Wrong?

**A frozen ECG foundation model versus supervised baselines: calibration and conformal coverage of 12-lead ECG diagnosis across patient subgroups and signal corruptions (PTB-XL)**

**Live dashboard and case explorer:** https://varunkumar98.github.io/ecg-conformal-calibration/

## Findings so far

- **Accuracy (RQ1).** A frozen HuBERT-ECG (base) with a linear probe trails both supervised baselines on PTB-XL superclasses. Test macro AUROC: 0.890 for the probe, against 0.917 for LightGBM and 0.912 for the 1D ResNet.
- **Why.** Most of the gap is in hypertrophy, and it traces to the model's required per-lead min-max normalisation, which discards QRS voltage. Adding 12 lead amplitudes brings HYP to the ResNet's level (0.883 vs 0.885); the variant is carried forward as `hubert_amp`.
- **Calibration (RQ2).** The less accurate foundation-model probes are *as well calibrated* as LightGBM, with macro ECE about 0.02 and no significant difference between them. The ResNet is the only clearly over-confident model (temperatures 1.25–1.49). Temperature scaling on fold 9 fixes it, bringing it level with the others.
- **Subgroups.** After temperature scaling, every model is about twice as miscalibrated in patients ≥75 as in patients aged 40–59. All of them over-predict NORM in the elderly by 6–9 points and under-predict MI, STTC and CD. None of the models sees age, and a single global temperature can't correct a group-specific shift. This motivates group-conditional methods in RQ3.
- **Conformal (RQ3).**
  - *Overall coverage holds:* split conformal reaches its 90% target overall (0.898–0.900) for every model.
  - *Older patients under-covered:* patients ≥75 get only 0.86–0.87, and under-40s 0.94–0.95. Mondrian by age restores 0.89–0.91 in every age group.
  - *Disease labels mostly missed:* with marginal sets, a hypertrophy patient's HYP label is in the set only 27–42% of the time, because the 90% target is met mostly on healthy patients. Mondrian by age makes this worse for younger patients.
  - *Label-conditional fix:* label-conditional conformal restores 86–92% coverage of present diseases. The cost is more "unsure" answers (14–20% ambiguous labels), and that cost orders the models exactly as accuracy does: the frozen probe pays the most, so it *knows* when it's unsure.
- **Corruptions (RQ4).** Every guarantee fit on clean data weakens under signal corruption. How much depends on the corruption and the model:
  - *Noise:* the frozen probe is by far the least robust. Macro AUROC falls 0.25 at 0 dB SNR (LightGBM: 0.04), and split-conformal coverage drops to 0.75–0.78. Its "unsure" rate barely rises, so it is **confidently wrong** under noise: it doesn't know when it's wrong once the input shifts.
  - *Baseline wander:* the ResNet suffers most (AUROC −0.09 at 1 mV).
  - *One flat lead:* AUROC barely moves (at most −0.021) for any model. But the amplitude features in HuBERT + amp. go out of range and break its thresholds (coverage −0.30 with aVR zeroed).
- **Saliency.** Lead-level attributions pass a deletion test only when signed. Unsigned |IG| maps track input amplitude and look the same for a random-weight network.
  - *Supervised models:* their hypertrophy evidence sits where the textbook voltage criteria look (V5/V6).
  - *HuBERT probe:* it spreads half its attribution over flat, isoelectric stretches of signal, where there is little cardiac signal but plenty of noise. That fits, but doesn't prove, its noise fragility.
- **Trust layer.** A label-free signal-quality index, plus conformal thresholds calibrated per quality band, plus a "re-record" guard for flat leads. Under strong noise it recovers 3–18 points of coverage, and up to 24 points of disease coverage for the frozen model. It catches every disconnected electrode with no false alarms, and leaves clean-data coverage unchanged.
  - *Mild noise is fine:* on technician-flagged noisy hospital ECGs, the existing guarantee already roughly holds (coverage 0.88–0.89).
  - *Costs:* the frozen model pays for its protection with more "unsure" answers, including on clean data.
- **Demo and paper (Phase 8).** A Gradio demo replays every model's answers for any test ECG and corruption, with and without the trust layer. Four paper tables and a workshop draft are generated from the result tables.
- **Scope.** This concerns a *frozen* base model with a linear probe, which is the setting a compute-limited user would deploy. It isn't a claim about fine-tuned foundation models. RQ2–RQ4 ask whether the less accurate model at least knows when it is wrong.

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
| 2 | 1D ResNet | done (seeds 42, 43; see notes) |
| 3 | HuBERT-ECG embeddings + linear probe (+ amplitude variant) | done |
| 4 | Calibration | done |
| 5 | Conformal + subgroups | done |
| 6 | Corruptions | done |
| 7 | Saliency | done |
| 7b | Signal-quality-aware trust layer | done |
| 8 | Gradio demo, paper tables, draft | done |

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

## Phase 2: 1D xResNet from scratch

`src/ecgcp/models/xresnet1d.py`: 1D ResNet with the ResNet-D tricks (3-conv stem, AvgPool shortcut, zero-initialised residual BN, concat-pool head). Blocks [2,2,2,2], widths [64,128,192,256], kernel 5, 2.45M parameters. Input is the full 12 × 1000 signal, standardized per lead with train-fold statistics. AdamW + one-cycle LR (1e-3), BCE, batch 64, early stopping on fold-8 macro AUROC (patience 8). **No data augmentation**, so noise and baseline-wander robustness (RQ4) isn't trained in.

```bash
uv run python scripts/20_train_resnet.py --benchmark   # ~25 s/epoch on M2 MPS, 550 MB RAM + 320 MB MPS
uv run python scripts/20_train_resnet.py               # ~8 min (early-stopped at epoch 23, best epoch 15)
```

Test fold 10 (n = 2,158), 95% patient-bootstrap CI:

| Class | AUROC | AUPRC | Δ AUROC vs LightGBM |
|---|---|---|---|
| NORM | 0.937 [0.928, 0.947] | 0.914 [0.897, 0.929] | 0.000 |
| MI | 0.908 [0.893, 0.922] | 0.798 [0.763, 0.827] | −0.012 |
| STTC | 0.927 [0.914, 0.940] | 0.817 [0.784, 0.848] | −0.007 |
| CD | 0.902 [0.882, 0.920] | 0.817 [0.785, 0.849] | **+0.010** |
| HYP | 0.885 [0.860, 0.906] | 0.624 [0.567, 0.674] | −0.018 |
| **Macro** | **0.912 [0.904, 0.920]** | **0.794 [0.776, 0.811]** | −0.005 |

A second seed (`--seed 43`) reaches test macro AUROC 0.914 [0.906, 0.921] (`results/tables/seeds/`), so the result is stable across seeds. Macro Brier 0.092 [0.087, 0.097]. The model overfits after epoch 15 (train BCE 0.21 → 0.07 while dev BCE rises), so this single-seed, unaugmented run is likely below the architecture's potential. Published xresnet1d results on PTB-XL superclasses are about 0.92–0.93 with random-crop training.

## Phase 3: frozen HuBERT-ECG + linear probe

**Backbone.** [`Edoardo-Coppola/hubert-ecg-base`](https://huggingface.co/Edoardo-Coppola/hubert-ecg-base): 93M parameters, self-supervised on 9.1M 12-lead ECGs, CC BY-NC 4.0. It's pinned to Hub commit `8ffa1ad` and loaded as a plain `transformers.HubertModel`. The checkpoint's pre-training heads are dropped, so the authors' package and its dependencies aren't needed. The weights are frozen (eval mode, no gradients) and never fine-tuned.

**Preprocessing** (`src/ecgcp/models/hubert_ecg.py`) reproduces the authors' code (`hubert_ecg/utils.py`, `dataset.py`):
1. FIR band-pass at 0.05–47 Hz. Verified identical to biosppy's filter (max abs diff 0).
2. Resample to 500 Hz.
3. Min-max scale each lead to [−1, 1].
4. Cut a 5 s window.
5. Flatten the leads lead-major and decimate by 5, giving 12 leads × 5 s at 100 Hz concatenated (6,000 samples).

Each 10 s record gives two non-overlapping windows (0–5 s and 5–10 s).

**Embedding cache.** Every layer's hidden states (CNN projection + 12 transformer layers) are time-mean-pooled for both windows and cached once in `data/processed/hubert_emb_f16.npy` (21,799 × 2 × 13 × 768, float16, 870 MB).
- Extraction took 12.4 min on M2 MPS at batch 32 windows, using about 1.2 GB RAM and 1.4 GB MPS.
- MPS and CPU embeddings agree to cosine 0.9999998.

Embedding every fold, including the test fold, fits nothing, so it can't leak labels.

**Probe** (`src/ecgcp/models/linear_probe.py`): L2-regularised multi-label logistic regression, fit with full-batch L-BFGS. It reaches the same optimum as sklearn's `LogisticRegression` (verified in `tests/test_hubert_probe.py`). The protocol matches LightGBM:
1. Fit standardizer and probe on folds 1–7, then choose layer and C on fold-8 macro AUROC (13 layers × 7 values of C).
2. Refit on folds 1–8.
3. Predict folds 9 and 10.

```bash
uv run python scripts/30_extract_hubert.py          # ~12 min, resumable
uv run python scripts/31_train_probe.py             # ~16 min grid + refit
uv run python scripts/31_train_probe.py --with-amplitudes   # ~1.5 min (C only)
uv run python scripts/32_compare_models.py          # paired test comparison of all models
uv run python scripts/33_hubert_amplitude_diagnostic.py
```

**Selection** (fold 8). Dev AUROC peaks at **layer 5** (0.907, C = 0.03) and falls to 0.887 at layer 12 (`results/figures/phase3_hubert_layers.*`); the middle layers transfer best. Averaging the two windows beats either window alone (0.907 vs 0.901 / 0.900).

Test fold 10 (n = 2,158), 95% patient-bootstrap CI. Δ is the paired patient-bootstrap difference against LightGBM (`results/tables/compare_test_auroc_deltas.csv`):

| Class | AUROC | AUPRC | Δ AUROC vs LightGBM |
|---|---|---|---|
| NORM | 0.923 [0.911, 0.934] | 0.887 [0.866, 0.907] | −0.014 [−0.021, −0.007] |
| MI | 0.889 [0.873, 0.903] | 0.754 [0.714, 0.787] | −0.031 [−0.044, −0.019] |
| STTC | 0.916 [0.903, 0.929] | 0.786 [0.750, 0.819] | −0.019 [−0.027, −0.010] |
| CD | 0.892 [0.874, 0.909] | 0.789 [0.749, 0.822] | 0.000 [−0.013, +0.013] |
| HYP | 0.830 [0.802, 0.856] | 0.512 [0.449, 0.570] | **−0.073 [−0.095, −0.052]** |
| **Macro** | **0.890 [0.881, 0.898]** | **0.745 [0.726, 0.763]** | −0.027 [−0.034, −0.020] |

Macro Brier 0.099 [0.094, 0.104]. The frozen probe is significantly below both supervised baselines (vs ResNet: −0.022 [−0.028, −0.015]).

**Why HYP: the preprocessing removes voltage.** Hypertrophy criteria are largely QRS-amplitude criteria, and the model's required per-lead min-max scaling discards absolute amplitude. On fold 8 only (`results/tables/phase3_hubert_amplitude_diagnostic.csv`), appending the 12 raw per-lead log peak-to-peak amplitudes to the layer-5 embedding raises HYP dev AUROC from **0.831 to 0.892**, while the other classes change by ≤ 0.001. The amplitudes alone give HYP 0.822. The deficit comes from the input normalisation, not from what the representation learned.

**Variant `hubert_amp`, carried into Phases 4–6.** This is the same probe with the 12 log amplitudes appended (`scripts/31_train_probe.py --with-amplitudes`). The layer is fixed to the embedding-only choice (5); only C is re-selected on fold 8 (0.03). Test fold 10:

| Model | Macro AUROC | Macro AUPRC | HYP AUROC | Brier |
|---|---|---|---|---|
| HuBERT-ECG probe | 0.890 [0.881, 0.898] | 0.745 [0.726, 0.763] | 0.830 [0.802, 0.856] | 0.099 |
| HuBERT-ECG + amplitudes | 0.901 [0.893, 0.909] | 0.763 [0.745, 0.780] | 0.883 [0.861, 0.904] | 0.097 |

Paired deltas:
- vs the plain probe: HYP +0.053 [+0.035, +0.072], every other class within ±0.002, none significant.
- vs the ResNet: HYP equal (−0.001 [−0.020, +0.019]); the ResNet still leads on macro by 0.011 [0.004, 0.017] through NORM, MI and STTC.

Phases 4–6 evaluate all four models: `lgbm`, `resnet1d`, `hubert` and `hubert_amp`.

## Phase 4: calibration (RQ2)

`scripts/40_calibration.py` (`configs/calibration.yaml`, `src/ecgcp/eval/calibration.py`), about 2 min:
- **Calibration target.** Each superclass is a binary sigmoid output, so calibration is assessed per class on P(y_c = 1) and macro-averaged.
- **Temperature scaling.** One temperature per model and class, fit by minimising log loss on **fold 9 only** and applied to fold 10. Rows and folds are asserted, and AUROC is asserted unchanged.
- **Metrics.** ECE with 15 equal-width bins (primary), equal-mass adaptive ECE, Brier and log loss.
- **Statistics.** Plug-in ECE is biased upward in finite samples, and bootstrap resampling inflates it further, so plain percentile CIs can exclude the point estimate. Every metric is therefore reported as a **bootstrap bias-corrected estimate (2·plug-in − bootstrap mean) with a basic patient-bootstrap 95% CI**, with the plug-in value kept in the table. All 8 prediction sets (4 models × raw/scaled) share the same resamples, so every comparison is a paired difference, and the p-values are computed from the same distribution as the CIs.

Test fold 10, macro over classes:

| Model | ECE raw | ECE temp. scaled | Δ ECE (TS − raw) | NLL (TS) | Brier (TS) | Temperatures |
|---|---|---|---|---|---|---|
| LightGBM | 0.021 [0.015, 0.026] | 0.017 [0.012, 0.021] | −0.004 [−0.008, −0.000], p = 0.02 | 0.285 | 0.087 | 1.06–1.14 |
| xResNet1d | **0.043 [0.036, 0.049]** | 0.019 [0.014, 0.024] | **−0.024 [−0.029, −0.019], p = 0.001** | 0.294 | 0.089 | **1.25–1.49** |
| HuBERT-ECG probe | 0.021 [0.015, 0.027] | 0.014 [0.010, 0.019] | −0.007 [−0.012, −0.003], p = 0.001 | 0.320 | 0.099 | 1.04–1.19 |
| HuBERT-ECG + amp. | 0.019 [0.014, 0.025] | 0.017 [0.013, 0.022] | −0.002 [−0.006, +0.002], p = 0.26 | 0.312 | 0.096 | 1.05–1.19 |

Plug-in macro ECE (raw → TS): 0.027 → 0.023, 0.046 → 0.026, 0.027 → 0.022, 0.026 → 0.024.

**Before scaling, only the ResNet is significantly worse calibrated**: +0.022 [0.016, 0.028] vs LightGBM, p = 0.001. It was early-stopped on AUROC while its dev loss was already rising (Phase 2), which is the textbook cause of over-confidence. **After scaling, no pair of models differs in ECE** (all |Δ| ≤ 0.005, p ≥ 0.10; `results/tables/phase4_calibration_deltas.csv`). Log loss still ranks the models by discrimination (LightGBM < ResNet < HuBERT + amp. < HuBERT, all p < 0.05), because log loss mixes calibration with discrimination. So the probe "knows when it's wrong" as well as the supervised models do, even though it's less often right.

**Subgroups** (`results/tables/phase4_calibration_subgroups.csv`, `results/figures/phase4_subgroup_ece.*`). These use bias-corrected macro ECE after scaling, with a patient-bootstrap CI within each group:

| Group (n) | LightGBM | xResNet1d | HuBERT probe | HuBERT + amp. |
|---|---|---|---|---|
| Male (1,110) | 0.016 [0.010, 0.022] | 0.023 [0.016, 0.029] | 0.012 [0.006, 0.018] | 0.016 [0.010, 0.022] |
| Female (1,048) | 0.023 [0.016, 0.030] | 0.023 [0.016, 0.030] | 0.018 [0.011, 0.024] | 0.019 [0.011, 0.026] |
| <40 (284) | 0.030 [0.020, 0.039] | 0.035 [0.025, 0.045] | 0.024 [0.013, 0.033] | 0.030 [0.020, 0.040] |
| 40–59 (639) | 0.019 [0.011, 0.026] | 0.027 [0.020, 0.034] | 0.019 [0.012, 0.026] | 0.020 [0.012, 0.027] |
| 60–74 (706) | 0.030 [0.021, 0.039] | 0.031 [0.022, 0.039] | 0.018 [0.009, 0.027] | 0.023 [0.014, 0.032] |
| **≥75 (529)** | **0.046 [0.034, 0.057]** | **0.040 [0.028, 0.051]** | **0.047 [0.035, 0.058]** | **0.043 [0.031, 0.053]** |

The ≥75 group is about twice as miscalibrated as 40–59 for every model, and calibration-in-the-large (mean predicted − observed prevalence) shows the direction. In ≥75, every model **over-predicts NORM by +0.06 to +0.09 and under-predicts MI, STTC and CD**, so older patients are predicted healthier than they are. Under-40s show the mirror image: NORM under-predicted, MI over-predicted. None of the models receives age or sex (checked: no demographic features among LightGBM's 196, and the signal models see only the ECG). Their predictions therefore regress toward the population prevalence, and one global temperature per class can't correct a group-dependent shift. Sex differences are small and overlap. Caveat: subgroup ECE uses fewer records (284–1,110) and is noisier; the CIs account for this.

Temperature-scaled predictions are saved as `results/predictions/<model>_ts_{val,test}.csv` for Phases 5–6. Phase 5 calibrates conformal sets on fold 9 too, but it builds them from raw logits, so fold 9 is never used twice (see below).

## Phase 5: conformal prediction across subgroups (RQ3)

`scripts/50_conformal.py` (`configs/conformal.yaml`, `src/ecgcp/eval/conformal.py`) runs in seconds. Target coverage is 90% (α = 0.1).

- **Prediction sets.** Each class gives a set ⊆ {absent, present}: {absent}, {present}, both (*ambiguous*) or none (*empty*). The score is LAC, s = −(2y−1)·logit, the logit-space form of 1 − p̂_y. The threshold is the ⌈(n+1)(1−α)⌉-th smallest fold-9 score, so **every quantile comes from fold 9** and is evaluated on fold 10.
- **Methods:**
  - *split (marginal)*: one quantile per class;
  - *Mondrian by sex* and *Mondrian by age*: one quantile per group and class;
  - *label-conditional*: one quantile per class and true label, which guarantees 90% among positives and among negatives separately;
  - *label × age*: label-conditional within each age group;
  - *joint*: one quantile on the max score over classes, which guarantees all 5 labels covered.
- **No fold-9 reuse.** Sets are built from raw logits. A per-class temperature rescales both labels' scores equally, so per-class sets are *identical* with or without temperature scaling (asserted in the script). The joint max-score sets are not invariant (different temperatures change which class attains the max), so raw logits are used throughout.
- **Statistics.** CIs are patient-bootstrap percentile intervals over the test fold, with one shared set of resamples, so model comparisons are paired. They reflect test-set noise only. A single calibration fold adds about ±0.009 SD to the coverage of a group with ~1,000 calibration records (Beta(k, n+1−k) theory).

**Overall (test, macro over classes).** Split conformal reaches 0.898–0.899 coverage with 4–8% ambiguous labels. But per-class 90% sets cover *all five* labels of a record only 63–66% of the time. The joint method restores 0.89–0.90 joint coverage at a steep price: 34–42% of labels become ambiguous.

**By age** (macro coverage; `results/figures/phase5_subgroup_coverage.*`):

| Model | Split: <40 | Split: ≥75 | Mondrian-age: <40 | Mondrian-age: ≥75 |
|---|---|---|---|---|
| LightGBM | 0.944 [0.928, 0.959] | **0.864 [0.849, 0.878]** | 0.906 [0.886, 0.924] | 0.887 [0.872, 0.901] |
| xResNet1d | 0.947 [0.931, 0.962] | **0.867 [0.854, 0.881]** | 0.896 [0.875, 0.917] | 0.898 [0.884, 0.910] |
| HuBERT probe | 0.938 [0.921, 0.953] | **0.859 [0.845, 0.872]** | 0.904 [0.883, 0.924] | 0.888 [0.875, 0.901] |
| HuBERT + amp. | 0.940 [0.924, 0.955] | **0.860 [0.846, 0.874]** | 0.910 [0.890, 0.930] | 0.888 [0.875, 0.902] |

With one quantile per class, coverage falls steadily with age, so the guarantee holds on average but not for the elderly. This is the Phase 4 age miscalibration carried into the sets. Mondrian by age brings every age group back to about 90%. Sex differences under split conformal are small (male 0.902–0.905, female 0.890–0.893). Under Mondrian by sex, females are at 0.882–0.886, which is within the calibration-draw variability noted above.

**Coverage of the disease when it is present** (`results/figures/phase5_positive_coverage.*`). Marginal coverage hides the clinically important failure. Coverage of the true label among positive records:

| Model | Split: MI | Split: CD | Split: HYP | Label-cond.: MI | Label-cond.: CD | Label-cond.: HYP | Ambiguous labels (label-cond.) |
|---|---|---|---|---|---|---|---|
| LightGBM | 0.68 | 0.64 | **0.42** | 0.90 | 0.89 | 0.86 | 0.140 |
| xResNet1d | 0.75 | 0.63 | **0.27** | 0.89 | 0.87 | 0.91 | 0.153 |
| HuBERT probe | 0.70 | 0.62 | **0.36** | 0.88 | 0.88 | 0.91 | 0.201 |
| HuBERT + amp. | 0.70 | 0.63 | **0.41** | 0.87 | 0.89 | 0.90 | 0.163 |

- **Split misses diseases.** Positives are a minority, so a 90% marginal guarantee is met largely on negatives. Split sets exclude the HYP label for 58–73% of hypertrophy patients.
- **Mondrian by age makes it worse for the young.** It equalises *marginal* coverage across age groups but tightens thresholds where negatives dominate. Hypertrophy coverage at ages 40–59 falls to 0.02–0.09, and MI coverage in under-40s to 0–0.14 (only 7 positives).
- **Label-conditional fixes it.** It restores coverage among positives to 0.86–0.92 for every class and model. Label × age does the same within age groups, apart from the under-40 STTC/CD cells with 20–37 positives, where intervals are wide.
- **The cost is ambiguity, ordered by accuracy.** Paired differences in ambiguous-label rate under label-conditional sets (`results/tables/phase5_efficiency_deltas.csv`):
  - LightGBM − HuBERT −0.061 [−0.070, −0.051];
  - ResNet − HuBERT −0.048 [−0.058, −0.039];
  - HuBERT + amp. − HuBERT −0.038 [−0.043, −0.033];
  - all pairs p ≤ 0.022.

  The less accurate model doesn't lose its guarantee; it pays for it with more "unsure" answers. That is what "knowing when it's wrong" should look like.

Tables:
- `phase5_conformal_summary.csv`: coverage, coverage among positives, ambiguous / empty / set size, per model × method × class;
- `phase5_conformal_subgroups.csv`: the same within each sex and age group, with calibration and test group sizes;
- `phase5_quantiles.csv`: every fitted threshold;
- `phase5_efficiency_deltas.csv`: paired model comparisons.

## Phase 6: robustness to test-time corruptions (RQ4)

Scripts:
- `scripts/60_make_corruptions.py`: writes corrupted copies of the test fold (`configs/corruptions.yaml`, `src/ecgcp/data/corruptions.py`);
- `61_corrupt_predict_lgbm.py`: LightGBM;
- `62_corrupt_predict_torch.py`: ResNet and HuBERT;
- `63_corruption_eval.py`: evaluation.

**Only fold 10 is corrupted.** The models, Phase 4 temperatures and Phase 5 conformal thresholds all stay as fit on clean data, so this measures what a deployed system would do when the signal quality drops.

**Corruptions** (each seeded by setting):
- *Gaussian noise:* SNR 20 / 10 / 5 / 0 dB, relative to each lead's own power.
- *Baseline wander:* a respiration-band (0.15–0.3 Hz) plus a slow (0.05–0.1 Hz) sinusoid, peak 0.5 or 1 mV, with lead-specific gain and sign.
- *One zeroed lead:* each of the 12, simulating a disconnected electrode.

That is 18 settings plus clean, stored as float16 (939 MB).

**What had to be recomputed.**
- LightGBM's neurokit2 features are re-extracted from every corrupted copy.
- HuBERT is re-embedded at the selected layer.
- The LightGBM model and both HuBERT probes weren't saved in Phases 1 and 3. They are refit with the same deterministic configuration, and each script asserts that the refit reproduces the saved clean test logits: LightGBM and both probes exactly (diff 0.0), ResNet to 4.8e-7. Features rebuilt from the float16 clean copy match the cached Phase 1 features.
- Runtime on the M2: about 25 min for LightGBM and about 35 min for ResNet + HuBERT.

**Statistics.** Patient-bootstrap intervals (1000 resamples, shared by every model and setting). Changes from clean are paired on the same resamples. ECE is bias-corrected as in Phase 4. Weighted AUROC is exact with ties and is tested against sklearn.

**Gaussian noise** (`results/figures/phase6_noise_wander.*`). Values are clean → 10 dB → 0 dB SNR:

| Model | Macro AUROC | Macro ECE | Split coverage | Disease coverage (label-cond.) | Ambiguous (label-cond.) |
|---|---|---|---|---|---|
| LightGBM | 0.917 → 0.912 → 0.880 | 0.017 → 0.014 → 0.061 | 0.898 → 0.896 → 0.869 | 0.896 → 0.889 → 0.866 | 0.140 → 0.157 → 0.249 |
| xResNet1d | 0.912 → 0.904 → 0.823 | 0.019 → 0.030 → 0.128 | 0.899 → 0.899 → 0.838 | 0.900 → 0.912 → 0.802 | 0.153 → 0.222 → 0.447 |
| HuBERT probe | 0.890 → 0.787 → 0.639 | 0.014 → 0.081 → 0.150 | 0.898 → 0.843 → 0.777 | 0.886 → 0.757 → 0.485 | 0.201 → 0.268 → 0.232 |
| HuBERT + amp. | 0.901 → 0.818 → 0.705 | 0.017 → 0.091 → 0.188 | 0.898 → 0.846 → 0.751 | 0.884 → 0.790 → 0.535 | 0.163 → 0.228 → 0.175 |

- **Accuracy.** The frozen foundation model is much the most fragile. At 10 dB, a level that still leaves the ECG readable, its macro AUROC already falls 0.103 [0.093, 0.114]. The supervised models lose 0.005–0.007.
- **Uncertainty doesn't follow accuracy.** The more useful contrast is how each model's uncertainty responds:
  - LightGBM and the ResNet widen their sets as noise grows. Label-conditional ambiguity rises +0.11 and +0.29 at 0 dB, so disease coverage stays at 0.87 and 0.80.
  - HuBERT's ambiguity rises only +0.03 (+0.01 with amplitudes) while its accuracy collapses, so disease coverage falls to 0.49–0.54.
  - At 0 dB, the HuBERT + amp. probe is still >90% confident on 53% of labels (62% clean). Its average P(NORM) falls from 0.47 to 0.08: it calls almost every record abnormal, confidently.
  - Its clean-data "knowledge" of its own uncertainty does not transfer to noisy inputs.
- **Cause unknown.** Why the representation is so noise-sensitive is not tested here. Candidates are the per-lead min–max scaling, which a noise spike rescales, and a pre-training distribution of clean 500 Hz signals.

**Baseline wander** (clean → 1 mV peak). The ordering flips:

| Model | AUROC change | Split-coverage change |
|---|---|---|
| ResNet | −0.090 [−0.100, −0.081] | −0.046 |
| LightGBM | −0.036 | −0.026 |
| HuBERT probe | −0.025 [−0.030, −0.020] | −0.020 |
| HuBERT + amp. | −0.024 | −0.016 |

HuBERT's 0.05 Hz high-pass preprocessing and the delineator-based features both partly remove the drift. The ResNet sees raw standardized signals and was trained without augmentation.

**One zeroed lead** (`results/figures/phase6_zero_lead.*`).
- All 48 model × lead AUROC changes are significant but small: at most −0.021 (LightGBM, V2), and a mean over leads of −0.005 to −0.014. Twelve leads carry a lot of redundancy.
- Coverage is different:
  - **HuBERT + amp. loses up to 0.30 split-conformal coverage** (aVR zeroed; −0.13 for lead I), while the plain probe on the same embeddings loses at most 0.022. A flat lead's log peak-to-peak amplitude is log(10⁻³) = −6.9, about 5.5 units below the training minimum (−1.37 for aVR), so the linear probe's logits shift for every class. Ranking survives, but the clean-fitted conformal thresholds do not.
  - LightGBM shows the same effect once: −0.105 coverage with V2 zeroed, where its V2-derived features leave the training range.
- Engineered input features that leave their training range can silently void a calibrated guarantee even when AUROC looks fine. A deployed system would need a lead-off check, or would need to clip each feature to its training range.

Tables:
- `phase6_corruption_metrics.csv`: model × setting × metric with CIs. Metrics are AUROC (macro and per class), ECE, split and label-conditional coverage, positive coverage per class, and ambiguity.
- `phase6_corruption_deltas.csv`: paired change vs clean, with p-values.

## Phase 7: what the models look at, and whether the maps can be trusted

Scripts:
- `scripts/70_attributions.py`: Integrated Gradients (Captum) for the ResNet and the HuBERT probe;
- `71_lgbm_shap.py`: exact TreeSHAP for LightGBM;
- `72_saliency_eval.py`: analysis.

Settings are in `configs/saliency.yaml` and helpers in `src/ecgcp/eval/attribution.py`.

**Sample.** 40 random test positives per class give 200 record–class pairs (197 records), the same for every model. Attribution targets the logit of the record's true class. Nothing is fit in this phase.

**Method.**
- **IG baselines:** a flat line in each model's input space. For the ResNet that is zero after train-fold standardization; for HuBERT, zero in its min–max-scaled input.
- **HuBERT attribution grid:** HuBERT's input after preprocessing is 12 leads × 500 samples per 5 s window (100 Hz). Its attributions therefore map one-to-one onto the record's lead × time grid without differentiating through the filter and resampler. The probe head runs the backbone truncated after the selected layer (5), which reproduces the saved test logits within 0.003.
- **Completeness** (attributions must sum to f(x) − f(baseline)):
  - ResNet: 256 steps, error at most 0.047 logits.
  - HuBERT: 128 steps; 56 pairs with error above 5% of the span were rerun at 512 steps. All pairs are now within 5% (median 0.05 logits; median span 7.2).
- **LightGBM:** its TreeSHAP values are exact, and they sum to the logit (error 1.8e-14).
- **Compute:** HuBERT IG took about 50 min on the M2 in total; everything else took minutes.
- **Saved probe:** the HuBERT probe is now saved (`data/checkpoints/hubert_probe.npz`).

**Which attributions can be trusted.** Each check uses per-record Spearman correlations, with bootstrap CIs over records (`results/tables/phase7_checks.csv`).

| Check | xResNet1d | HuBERT probe |
|---|---|---|
| Deletion: *signed* lead contribution vs logit drop when that lead is zeroed | **+0.65** [0.61, 0.68] | +0.19 [0.15, 0.23] |
| Deletion: *unsigned* lead share vs logit drop | +0.06 | +0.02 |
| Logit drop when zeroing the most-positive lead / an average lead / the most-negative lead (median) | +1.25 / +0.20 / −0.55 | +0.33 / +0.13 / −0.04 |
| Randomization: trained vs random-weight network, unsigned lead shares | **+0.87** (fails) | n/a |
| Randomization: trained vs random-weight network, signed lead contributions | +0.08 (passes) | n/a |
| Unsigned \|IG\| per lead vs \|input\| per lead | +0.90 (random net: +0.89) | +0.19 |

- **Unsigned maps fail.** They are mostly a picture of the input's amplitude: a network with random weights produces nearly the same map. This is the Adebayo et al. (2018) failure, and it also defeats the deletion test.
- **Signed lead contributions pass for the ResNet.** They predict what deleting a lead does (ρ = 0.65), and they change completely when the weights are randomized.
- **HuBERT passes only weakly** (ρ = 0.19), as expected for a model that mixes all leads through attention. Its lead-level attributions explain less of its behaviour.
- **Everything below therefore uses signed contributions in logit units.** These put IG and TreeSHAP on the same scale.

**Where the evidence comes from** (`results/figures/phase7_lead_contrib.*`, `results/tables/phase7_lead_contrib.csv`). Mean signed contribution to the true class's logit, top three leads:

| Class | LightGBM | xResNet1d | HuBERT probe |
|---|---|---|---|
| HYP | **V5 +0.97, V6 +0.82**, aVL +0.30 | **V6 +0.79, V5 +0.61**, aVF +0.50 | aVR +4.13, aVF +2.83, III +2.42 |
| MI | V2 +0.66, V3 +0.49, aVR +0.32 | V5 +0.63, V2 +0.59, V1 +0.53 | V5 +4.64, V4 +3.63, III +1.67 |
| CD | II +0.74, V1 +0.62, aVR +0.50 | aVL +0.82, III +0.79, V1 +0.63 | V1 +3.23, aVF +3.06, aVL +2.55 |
| STTC | aVR +0.67, V5 +0.58, V6 +0.41 | V6 +1.05, I +0.95, V2 +0.55 | aVL +3.02, aVF +2.06, aVR +1.62 |

- **Hypertrophy (HYP).** Both supervised models put their evidence where the standard voltage criteria look (R wave in V5/V6, Sokolow–Lyon). The frozen probe does not: its top leads are aVR, aVF and III.
- **MI and conduction disorders.** LightGBM's MI evidence is anterior (V2–V3), and its CD evidence includes V1, the lead where bundle-branch blocks show most clearly.
- **Agreement between models is low.** Class-level lead profiles correlate at ρ = −0.27 to +0.61 between models. Even models with similar AUROC read the ECG differently.

**When within the beat** (`results/figures/phase7_beat_profiles.*`, `results/tables/phase7_beat.csv`). Attribution is aligned on lead-II R peaks and summed over leads.
- **ResNet:** its evidence is concentrated on the QRS complex for every class, including STTC, whose defining changes lie after the QRS.
- **HuBERT:** its STTC and HYP evidence sits largely in the ST-T segment (net +2.1 logits per beat in 100–450 ms), which is the physiologically expected place for ST-T changes and for LVH strain. But its profiles are noisy, and its evidence is spread across the whole beat.
- **Flat segments.** 50% [49, 50] of HuBERT's |IG| falls on the flattest half of each lead's samples (0.5 = no preference for where the signal is). The ResNet's share is 19% and the random network's 13%. The example record (`results/figures/phase7_example.*`) shows HuBERT's attribution as fine speckle along the isoelectric baseline.

  Flat stretches carry little cardiac signal but plenty of noise, so a model that draws evidence from them would be expected to break when noise is added, which is what Phase 6 found. **This is a consistent explanation, not a tested cause.**

**Limitations.**
- 40 records per class.
- Positives only, regardless of whether the prediction was correct.
- Fixed QRS/ST-T windows rather than delineated ones.
- HuBERT attributions are w.r.t. its preprocessed input, not the raw signal.
- The randomization test was run for the ResNet only. Randomizing a 93M-parameter pre-trained backbone is a different question.

## Phase 7b: a signal-quality-aware trust layer

Phases 5–6 showed that a 90% guarantee calibrated on clean ECGs silently fails under noise, and that a disconnected electrode can void it (−0.30 coverage). This phase builds the missing deployment piece. It asks two questions:
- Can the guarantee be kept when recording quality drops?
- Does the system know when an ECG should simply be re-recorded?

We found no prior work that conditions conformal coverage of ECG diagnoses on measured signal quality, or that audits conformal coverage on PTB-XL's technician-annotated noisy recordings. Accuracy on those recordings has been studied (arXiv 2303.13915).

Scripts:
- `scripts/80_quality_index.py`: the signal quality index;
- `81_real_noise_audit.py`: the real-world audit;
- `82_make_cal_augment.py`: the noise-augmented calibration copies;
- `83_trust_eval.py`: the evaluation.

Settings are in `configs/trust.yaml` and the code in `src/ecgcp/quality/`.

**1. A label-free signal quality index (SQI).**
- *Inputs:* five descriptors per lead, computed from the raw signal alone:
  - 30–50 Hz power share (noise);
  - <0.7 Hz power share (baseline drift);
  - kurtosis (a clean ECG is peaky);
  - log amplitude;
  - flat-lead flag.
- *Model:* gradient-boosted trees fit on **folds 1–8** to PTB-XL's technician flags (static noise, burst noise, baseline drift, electrode problems). These flags are on 23% of records.
- *Sanity checks* (`results/tables/trust_sqi_checks.csv`):
  - **Technician flags on the test fold:** AUROC 0.72 for any flag (static noise 0.68, burst 0.67, drift 0.72). A logistic model on record summaries reached only 0.61.
  - **Ceiling on that AUROC:** flag rates range from 6% to 41% across annotating nurses and from 8% to 34% across sites, so the flags partly record *who annotated*, not only the signal.
  - **Synthetic corruption, never used to fit:** the score rises with Gaussian noise at every level (monotone) and with baseline wander. 94–96% of records score worse than their clean copy at 0 dB or 1 mV, but only 66–69% at mild 10–20 dB noise. This mild-noise blind spot is a known limitation.
  - **Flat leads:** 100% of zeroed-lead records are detected, and no PTB-XL record is falsely flagged.

**2. Real-world audit** (`results/tables/trust_real_noise_audit.csv`). This uses the existing models and Phase 5 thresholds on the 513 test ECGs that technicians flagged.
- *Technician flags:* all four models do slightly worse on flagged records, consistently in direction. AUROC drops by 0.012–0.018, and split-conformal coverage is 0.887–0.892 against 0.901–0.902. No single model's difference is significant (p = 0.08–0.31).
- *SQI quartiles:* no trend.
- *Conclusion:* PTB-XL's annotated noise is mild, and hospital-grade recordings keep the guarantee approximately. The Phase 6 failures need stronger degradation, such as ambulatory or wearable recordings, which is the case the next component targets.

**3. Quality-aware conformal with an input guard** (`src/ecgcp/quality/trust.py`). The output for each record is either **RE-RECORD**, or for each class one of {absent}, {present}, {unsure}.
- **Guard:** any flat lead means RE-RECORD (a disconnected electrode).
- **Thresholds:** label-conditional (one per class and true label), and Mondrian over 4 equal-mass SQI bins.
- **Calibration pool:** fold 9 plus two copies of fold 9 with Gaussian noise at a random SNR between 0 and 30 dB per record. Baseline wander, lead-off and real technician-flagged noise are **never** used to calibrate.
- **Checks on the pipeline:**
  - each model reproduces its saved fold-9 logits on the clean copy;
  - the augmentation hits its target SNR (median error 0.05 dB);
  - a synthetic unit test shows binning restores coverage in a noisy bin where one threshold under-covers.
- **Bin separation:** severe corruption lands in the worst bin (91% of 0 dB records; 76% of 1 mV wander, an unseen type). Clean records spread over all four bins (36 / 30 / 22 / 13%).

**Results** (`results/tables/trust_eval*.csv`, `results/figures/trust_coverage.*`). These are paired changes against the Phase 5 label-conditional baseline, patient-bootstrap 95% CI:

| Setting | Model | Coverage | Disease coverage | Ambiguous |
|---|---|---|---|---|
| clean | LightGBM / ResNet | +0.001 / −0.001 | −0.004 / −0.005 | +0.002 / **−0.007** |
| clean | HuBERT / + amp. | −0.002 / +0.011 | +0.031 / +0.019 | **+0.079 / +0.054** |
| noise 5 dB | ResNet | +0.018 [0.014, 0.023] | +0.008 | **−0.043** |
| noise 5 dB | HuBERT | +0.087 [0.081, 0.093] | **+0.244** [0.229, 0.259] | +0.301 |
| noise 0 dB | LightGBM / ResNet | +0.032 / +0.070 | +0.017 / +0.029 | +0.004 / −0.015 |
| noise 0 dB | HuBERT / + amp. | +0.131 / +0.176 | +0.231 / +0.218 | +0.335 / +0.321 |
| wander 1 mV (unseen) | HuBERT / + amp. | −0.003 / +0.018 | +0.070 / +0.055 | +0.153 / +0.123 |
| wander 1 mV (unseen) | ResNet | +0.006 | +0.002 (n.s.) | −0.030 |
| zeroed lead (any) | all | — | — | **RE-RECORD on 100%**; 0% on clean |
| technician-flagged | all | 0.882–0.893 (baseline 0.878–0.890) | | |

- **LightGBM and the ResNet:** under noise the layer is a free improvement, with higher coverage at equal or *lower* ambiguity. On clean data it changes nothing.
- **Frozen foundation model:** it gains the most (disease coverage 0.49 → 0.72 at 0 dB, 0.60 → 0.85 at 5 dB, 0.84 → 0.91 under unseen wander). It pays for this in "unsure" answers, +8 points even on clean data. Clean records that land in mid-quality bins share thresholds with noisy calibration copies, and HuBERT's errors differ most between clean and noisy inputs.
- **Ablation (augmented calibration, no bins):** severe noise needs the bins. At 0 dB, HuBERT's disease coverage is 0.57 with augmentation alone against 0.72 with bins, and the bins also cost less on clean data (0.28 vs 0.32 ambiguous).
- **Limitations:**
  - Coverage is still below 90% at 0 dB.
  - The ResNet under unseen wander is not helped.
  - Bins were fixed in advance (4) and not tuned.
  - Within-bin exchangeability with real-world noise is an assumption that this evaluation tests but does not prove.
  - Calibration copies share patients with clean fold 9.

**Compute:** about 12 min, for features and HuBERT embeddings of the two calibration copies.

## Phase 8: demo, paper tables and draft

**Interactive demo** (`app/demo/`). Pick any of the 2,158 test ECGs, a recording condition (clean or one of the 18 corruptions) and a model; toggle the trust layer. *Show* narrows the list to one diagnosis or to the explained ECGs, and Previous / Next / Random step through it. Three tabs:
- **Diagnose**: the single view described below.
- **Stress test**: the chosen ECG and model under all 19 conditions, one row each: answer and probability per class, wrong answers outlined, a right / unsure / wrong tally, and re-record rows where the flat-lead guard fires.
- **Compare models**: the four models on the same ECG and condition, in the same layout.

The Diagnose tab shows:
- the 12-lead signal exactly as that model received it;
- temperature-scaled probabilities and the conformal answer per class (absent / present / unsure);
- the signal-quality band, and RE-RECORD when a lead is flat;
- for the 197 attributed ECGs, signed Integrated Gradients shading over the trace and per-lead contributions (TreeSHAP for LightGBM).

It opens in a light theme; the Light / Dark switch in the header restyles the page and redraws the figures in the matching palette.

The demo runs no model. `scripts/90_demo_cache.py` refits the Phase 5 and 7b conformal predictors exactly as `83_trust_eval.py` does, caches every answer (6.6 MB), and asserts that the cache reproduces all 104 coverage values in `trust_eval.csv`. This also sidesteps the LightGBM/PyTorch OpenMP clash and keeps memory under 2 GB.

```bash
uv run python scripts/90_demo_cache.py      # ~10 s
uv run python app/demo/app.py               # http://127.0.0.1:7860
```

`scripts/92_space_bundle.py` writes a self-contained Hugging Face Space (about 150 MB): the app, the cache, the attributions, and signals for 299 test ECGs (all 197 explained plus a class-stratified sample), since the full corrupted test set is ~940 MB.

**Paper tables** (`paper/tables/`, LaTeX + Markdown), generated from `results/tables/` by `scripts/91_paper_tables.py`:

| Table | Content |
|---|---|
| 1 | Macro AUROC, AUPRC, ECE before and after temperature scaling, Brier, temperatures |
| 2 | Conformal coverage overall, for patients ≥75 (single threshold vs per age band), hypertrophy caught (single vs label-conditional), unsure rate |
| 3 | AUROC under 0 dB noise, 1 mV wander and the worst flat lead; disease coverage at 0 dB with and without the trust layer, with paired change |
| 4 | Attribution checks: completeness, deletion and randomization, signed vs unsigned |

**Draft** (`paper/draft.md`): a 4-page workshop write-up of Phases 1–7b. Every number in it comes from the tables above. References are listed for checking before submission.

## Dashboard

`app/dashboard/` is a dependency-free web dashboard with two parts. It uses a card layout with a left navigation rail, which becomes a bottom bar below 720 px. It has a light theme (the default) and a dark theme, toggled from the rail; the choice is remembered. Both themes use the same validated categorical palette, stepped per surface, and the charts redraw when the theme changes.

**Results explorer.** Built from `results/tables/*.csv` and the saved test predictions (`app/dashboard/results.py`, served at `/api/results`). Model chips pick which of the four models are compared on every view; each view has its own controls, and every chart can be enlarged into a centred focus view (Esc to close). Each card opens with a one-line finding computed from the data shown, for example the range across models or the lowest subgroup, and its (i) button opens a one-paragraph definition of the metric.

| View | Shows | Controls |
|---|---|---|
| Overview | Split sizes; one card per model (macro AUROC with CI, AUROC-vs-noise sparkline, ECE, ambiguity, 0 dB coverage); AUROC, ECE and positive-class coverage by class; macro AUROC vs noise; all held-out metrics with 95% CIs | – |
| Accuracy | Per-class AUROC/AUPRC with CIs; paired bootstrap differences with p-values | Metric; model A vs B |
| Calibration | Reliability diagram; ECE by sex and age band for the selected class or macro | Class; raw vs temperature-scaled; class / macro |
| Uncertainty | Conformal coverage by patient group; disease coverage and unsure rate per class | Conformal method (6); class |
| Robustness | Noise, baseline wander and flat-lead curves; per-model worst case | Corruption; measure; trust layer on/off |
| Explainability | Signed lead-contribution heatmap; pass/fail sanity checks | Diagnosis |
| Cases | The demo below in the browser: one test ECG at a time, as Diagnose / Stress test / Compare models | Show filter; ECG with Previous / Next / Random (also ← →); condition; model; trust layer |
| Training | The live training monitor below | Run |

**Case explorer.** The Gradio demo's three views rebuilt without a server, so they run on the static snapshot. `scripts/93_explorer_data.py` exports the same 299 test ECGs as the Space bundle (55 MB): every model's probabilities and standard / trust-layer answers for all 19 conditions, signals as int16 microvolts, and the demo's attribution shading. Lead-off conditions are rebuilt in the browser from the clean signal with one lead zeroed, which the script verifies for every ECG. A test checks the exported answers and probabilities against `app/demo/core.Demo`; all 45,448 ECG × model × condition × trust combinations match. Rows in the stress-test and comparison tables select that condition or model.

Reliability bins are the only values computed here (10 equal-width bins of the saved test probabilities, bins with fewer than 5 ECGs dropped).

**Training monitor.** The run's status and progress; live KPIs (epoch, dev macro AUROC, dev and train loss, throughput, RAM/MPS memory); animated loss and per-class AUROC curves (click a legend entry to hide a line, double-click to show it alone); per-class bars; a run history you can click to view any past run.

```bash
uv run python app/dashboard/server.py            # open http://127.0.0.1:8765
uv run python scripts/20_train_resnet.py --seed 43   # in another terminal: streams live
uv run python scripts/93_explorer_data.py                          # case explorer data (~5 s, needs the demo cache)
uv run python app/dashboard/server.py --export results/dashboard   # static snapshot (index.html + state.json + results.json + cases/)
```

Updates are pushed with Server-Sent Events whenever a run's log files change, so there is no fixed polling interval. The monitor only reads what experiments already write (`results/runs/live/<run_id>/{status.json,events.jsonl}` via `ecgcp.utils.live.LiveLogger`, and the result tables), so training never depends on it. Extra seeds (`--seed N`) write `*_seedN` outputs and `results/tables/seeds/`, so they never overwrite the primary run.

> **macOS note:** LightGBM (Homebrew `libomp`) and PyTorch each load their own OpenMP runtime and **segfault in the same process**. Keep them in separate scripts. The leakage test runs LightGBM in a subprocess for this reason.

## Repository layout

```
configs/      YAML configs (one per experiment)
src/ecgcp/    data, features, models, calibration, conformal, corruptions, eval, utils
scripts/      one entry point per experiment (numbered by phase)
tests/        pytest
results/      tables/ and figures/ (tracked); runs/ (raw logs, git-ignored)
notebooks/    EDA only
app/          dashboard/ (results explorer, case explorer, training monitor), demo/ (Gradio)
paper/        draft.md, tables/ (generated)
data/         raw + processed data (git-ignored)
```

Runs are logged to `results/runs/runs.csv` (config, seed, metrics) and one JSON per run via `ecgcp.utils.common.log_run`. Per-record predictions (logits + probabilities, all models, folds 9 and 10) go to `results/predictions/<model>_<split>.csv`. All later phases read only these files.

## Reproducing tables and figures

| Output | Command |
|---|---|
| `results/tables/eda_*.csv`, `results/figures/eda_*` | `uv run python scripts/02_eda.py` |
| `results/tables/interval_validation.csv` | `uv run python scripts/10_validate_intervals.py` |
| `results/tables/phase2_resnet1d_metrics.csv`, `results/predictions/resnet1d_*.csv` | `uv run python scripts/20_train_resnet.py` |
| `results/tables/phase1_lgbm_metrics.csv`, `phase1_lgbm_importance.csv`, `results/figures/phase1_lgbm_importance.*` | `uv run python scripts/11_extract_features.py && uv run python scripts/12_train_lgbm.py` |
| `results/tables/phase3_hubert_metrics.csv`, `phase3_hubert_layer_grid.csv`, `results/figures/phase3_hubert_layers.*`, `results/predictions/hubert_*.csv` | `uv run python scripts/30_extract_hubert.py && uv run python scripts/31_train_probe.py` |
| `results/tables/phase3_hubert_amp_metrics.csv`, `results/predictions/hubert_amp_*.csv` | `uv run python scripts/31_train_probe.py --with-amplitudes` |
| `results/tables/phase4_*.csv`, `results/figures/phase4_*`, `results/predictions/*_ts_*.csv` | `uv run python scripts/40_calibration.py` |
| `results/tables/phase4_calibration_subgroups_by_class.csv` | `uv run python scripts/41_calibration_subgroups_by_class.py` (after 40; ~30 s) |
| `results/tables/phase5_*.csv`, `results/figures/phase5_*` | `uv run python scripts/50_conformal.py` |
| `data/processed/corrupted/*.npy`, `results/tables/phase6_*.csv`, `results/figures/phase6_*` | `uv run python scripts/60_make_corruptions.py && uv run python scripts/61_corrupt_predict_lgbm.py && uv run python scripts/62_corrupt_predict_torch.py && uv run python scripts/63_corruption_eval.py` (~60 min) |
| `data/processed/attr/*`, `results/tables/phase7_*.csv`, `results/figures/phase7_*` | `uv run python scripts/70_attributions.py && uv run python scripts/70_attributions.py --models hubert --refine && uv run python scripts/71_lgbm_shap.py && uv run python scripts/72_saliency_eval.py` (~55 min) |
| `data/processed/quality/*`, `results/tables/trust_*.csv`, `results/figures/trust_coverage.*` | `uv run python scripts/80_quality_index.py && uv run python scripts/81_real_noise_audit.py && uv run python scripts/82_make_cal_augment.py && uv run python scripts/61_corrupt_predict_lgbm.py --in-dir data/processed/quality/cal --split val --names clean aug0 aug1 --prefix calaug && uv run python scripts/62_corrupt_predict_torch.py --in-dir data/processed/quality/cal --split val --names clean aug0 aug1 --prefix calaug && uv run python scripts/83_trust_eval.py` (~15 min; needs Phase 6 outputs) |
| `data/processed/demo/cache.npz` (demo) | `uv run python scripts/90_demo_cache.py` (needs Phase 6 and 7b outputs) |
| `data/processed/demo/explorer/*` (case explorer) | `uv run python scripts/93_explorer_data.py` (after 90) |
| `paper/tables/*` | `uv run python scripts/91_paper_tables.py` |
| `results/tables/compare_test_auroc_deltas.csv` | `uv run python scripts/32_compare_models.py` |
| `results/tables/phase3_hubert_amplitude_diagnostic.csv` | `uv run python scripts/33_hubert_amplitude_diagnostic.py` |
