"""Label-free signal quality index (SQI) for 12-lead ECGs (Phase 7b, trust layer).

Per-lead descriptors computed from the raw signal only (no diagnosis labels, no model outputs):
  hf    share of power in 30-50 Hz (muscle / static noise; ECG energy is mostly below 30 Hz)
  lf    share of power below 0.7 Hz (baseline wander)
  kurt  kurtosis after a 0.7 Hz high-pass (a clean ECG is peaky, Gaussian noise has kurtosis 3)
  ptp   log peak-to-peak amplitude
  flat  1 if the lead is flat (peak-to-peak < flat_mv): a disconnected electrode
Record features are the mean / max / min of each descriptor over leads plus the flat-lead count.
`QualityModel` maps them to one score with a logistic regression fit on the TRAINING folds to the
PTB-XL technicians' quality annotations (static/burst noise, baseline drift, electrode problems).
"""
from __future__ import annotations

import numpy as np
from scipy import signal, stats

DESCRIPTORS = ["hf", "lf", "kurt", "ptp"]
FLAT_MV = 0.05


def lead_descriptors(x: np.ndarray, fs: int = 100) -> np.ndarray:
    """(N, 12, T) mV -> (N, 12, 5) [hf, lf, kurt, ptp, flat]."""
    x = np.asarray(x, np.float64)
    x = x - x.mean(-1, keepdims=True)
    f, P = signal.periodogram(x, fs=fs, axis=-1)
    tot = P[..., 1:].sum(-1) + 1e-12
    hf = P[..., f >= 30].sum(-1) / tot
    lf = P[..., (f > 0) & (f < 0.7)].sum(-1) / tot
    sos = signal.butter(2, 0.7, "highpass", fs=fs, output="sos")
    k = stats.kurtosis(signal.sosfiltfilt(sos, x, axis=-1), axis=-1, fisher=False)
    ptp = np.ptp(x, -1)
    flat = (ptp < FLAT_MV).astype(float)
    k = np.where(flat > 0, 3.0, np.nan_to_num(k, nan=3.0))           # a flat lead has undefined kurtosis
    hf, lf = np.where(flat > 0, 0.0, hf), np.where(flat > 0, 0.0, lf)
    return np.stack([hf, lf, np.log(k), np.log(ptp + 1e-3), flat], -1)


def record_features(d: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """(N, 12, 5) lead descriptors -> (N, F) record features and their names."""
    cols, names = [], []
    for j, n in enumerate(DESCRIPTORS):
        v = d[..., j]
        live = np.where(d[..., 4] > 0, np.nan, v)                    # ignore flat leads in the summaries
        for agg, fn in [("mean", np.nanmean), ("max", np.nanmax), ("min", np.nanmin)]:
            with np.errstate(all="ignore"):
                c = fn(live, 1)
            cols.append(np.nan_to_num(c, nan=0.0)); names.append(f"{n}_{agg}")
    cols.append(d[..., 4].sum(1)); names.append("n_flat")
    return np.stack(cols, 1), names


def compute(X, rows=None, fs: int = 100, batch: int = 2000) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Memmap-friendly: returns (lead descriptors (N,12,5), record features (N,F), names)."""
    rows = np.arange(len(X)) if rows is None else np.asarray(rows)
    D = np.concatenate([lead_descriptors(np.asarray(X[rows[i:i + batch]], np.float32), fs)
                        for i in range(0, len(rows), batch)])
    F, names = record_features(D)
    return D, F, names


def model_inputs(D: np.ndarray) -> np.ndarray:
    """Quality-model inputs: the per-lead descriptors (12 x 5) plus the record summaries."""
    return np.hstack([D.reshape(len(D), -1), record_features(D)[0]])


class QualityModel:
    """Gradient-boosted trees: model_inputs -> log-odds that a technician flagged a quality issue.
    Fit on training folds only; internal early stopping uses a split of those training records."""

    def __init__(self, seed: int = 0):
        self.seed = seed

    def fit(self, Z: np.ndarray, y: np.ndarray):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.m_ = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True,
                                                 random_state=self.seed).fit(Z, y)
        return self

    def score(self, Z: np.ndarray) -> np.ndarray:
        """Higher = worse quality."""
        return self.m_.decision_function(Z)
