"""Calibration metrics and per-class temperature scaling for multi-label sigmoid outputs.

Each superclass is an independent binary problem, so calibration is assessed per class on
P(y_c = 1) ("class-wise" calibration) and macro-averaged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def ece_binary(y: np.ndarray, p: np.ndarray, n_bins: int = 15, adaptive: bool = False) -> float:
    """Expected calibration error of P(y=1).

    Equal-width bins on [0, 1] by default; ``adaptive=True`` uses equal-mass (quantile) bins.
    ECE = sum_b (n_b / n) * |mean(y in b) - mean(p in b)|.
    """
    y, p = np.asarray(y, float), np.asarray(p, float)
    if adaptive:
        edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    else:
        idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    n = len(p)
    cnt = np.bincount(idx, minlength=n_bins)
    sy = np.bincount(idx, weights=y, minlength=n_bins)
    sp = np.bincount(idx, weights=p, minlength=n_bins)
    nz = cnt > 0
    return float(np.sum(np.abs(sy[nz] - sp[nz])) / n)


def log_loss_binary(y, p, eps=1e-12) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def calibration_metrics(Y: np.ndarray, P: np.ndarray, classes: list[str], n_bins: int = 15) -> dict[str, float]:
    out = {}
    for k, c in enumerate(classes):
        out[f"ece_{c}"] = ece_binary(Y[:, k], P[:, k], n_bins)
        out[f"aece_{c}"] = ece_binary(Y[:, k], P[:, k], n_bins, adaptive=True)
        out[f"brier_{c}"] = float(np.mean((P[:, k] - Y[:, k]) ** 2))
        out[f"nll_{c}"] = log_loss_binary(Y[:, k], P[:, k])
    for m in ("ece", "aece", "brier", "nll"):
        out[f"{m}_macro"] = float(np.mean([out[f"{m}_{c}"] for c in classes]))
    return out


def bootstrap_calibration_many(Y, Ps: dict, groups, classes, n_boot=1000, seed=0, n_bins=15):
    """Patient-level cluster bootstrap of ``calibration_metrics`` for several prediction sets
    on the *same* resamples (so differences between them are paired).

    Returns (point, boots): point[name][metric] -> float, boots[name][metric] -> (n_boot,) array.
    """
    rng = np.random.default_rng(seed)
    point = {k: calibration_metrics(Y, P, classes, n_bins) for k, P in Ps.items()}
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    boots = {k: {m: np.empty(n_boot) for m in point[k]} for k in Ps}
    for b in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(len(uniq), size=len(uniq))])
        for k, P in Ps.items():
            for m, v in calibration_metrics(Y[idx], P[idx], classes, n_bins).items():
                boots[k][m][b] = v
    return point, boots


def _bc(est: float, boot: np.ndarray, alpha: float):
    """Bootstrap bias correction (Efron): est_bc = 2*est - mean(boot), and the basic interval
    = quantiles of 2*est - boot. Both come from the same distribution r = 2*est - boot, so the
    corrected estimate lies inside its interval and the p-value below agrees with the CI.
    """
    r = 2 * est - boot
    lo, hi = np.quantile(r, [alpha / 2, 1 - alpha / 2])
    return float(r.mean()), float(lo), float(hi), r


def summarize(point: dict, boots: dict, alpha: float = 0.05) -> pd.DataFrame:
    """Per metric: plug-in estimate, bias-corrected estimate and its basic bootstrap CI.

    ECE-type statistics are biased upward in finite samples (bin noise adds |error|), and
    resampling duplicates patients, which inflates them further; plain percentile intervals
    then sit above the plug-in estimate. Smooth metrics (Brier, NLL) have ~zero bias, so
    their corrected and plug-in estimates coincide.
    """
    rows = []
    for m, est in point.items():
        bc, lo, hi, _ = _bc(est, boots[m], alpha)
        rows.append({"metric": m, "plugin": est, "estimate": bc, "ci_low": lo, "ci_high": hi,
                     "bootstrap_bias": float(boots[m].mean() - est), "n_boot": len(boots[m])})
    return pd.DataFrame(rows).set_index("metric")


def paired_delta(point_a, boots_a, point_b, boots_b, metrics, alpha=0.05) -> pd.DataFrame:
    """a - b per metric on paired resamples: bias-corrected delta, basic CI, two-sided p."""
    rows = []
    for m in metrics:
        est = point_a[m] - point_b[m]
        bc, lo, hi, r = _bc(est, boots_a[m] - boots_b[m], alpha)
        tail = min((r <= 0).mean(), (r >= 0).mean())
        rows.append({"metric": m, "plugin_delta": est, "delta": bc, "ci_low": lo, "ci_high": hi,
                     "p_two_sided": max(2 * tail, 1 / len(r))})
    return pd.DataFrame(rows).set_index("metric")


class TemperatureScaler:
    """One temperature per class: p = sigmoid(logit / T_c), T_c fit by minimising NLL.

    Fit only on a held-out calibration fold. T > 1 softens (fixes over-confidence),
    T < 1 sharpens. Monotone in the logit, so AUROC/AUPRC are unchanged.
    """

    def __init__(self, log_t_bounds=(-3.0, 3.0)):
        self.bounds = log_t_bounds

    def fit(self, logits: np.ndarray, Y: np.ndarray) -> "TemperatureScaler":
        self.T_ = np.ones(logits.shape[1])
        self.at_bound_ = np.zeros(logits.shape[1], bool)
        for k in range(logits.shape[1]):
            f = lambda lt: log_loss_binary(Y[:, k], _sigmoid(logits[:, k] / np.exp(lt)))
            r = minimize_scalar(f, bounds=self.bounds, method="bounded", options={"xatol": 1e-6})
            self.T_[k] = float(np.exp(r.x))
            self.at_bound_[k] = min(abs(r.x - b) for b in self.bounds) < 1e-3
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        return logits / self.T_


def reliability_curve(y, p, n_bins=10):
    """Equal-width bins: (mean predicted, observed frequency, count) for non-empty bins."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins)
    nz = cnt > 0
    mp = np.bincount(idx, weights=p, minlength=n_bins)[nz] / cnt[nz]
    fy = np.bincount(idx, weights=y, minlength=n_bins)[nz] / cnt[nz]
    return mp, fy, cnt[nz]
