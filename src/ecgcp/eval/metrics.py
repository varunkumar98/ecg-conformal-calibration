"""Discrimination metrics with patient-level (cluster) bootstrap confidence intervals.

The test fold contains repeat ECGs of some patients, so records are not i.i.d.; we
resample *patients* with replacement and take all their records.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def per_class_metrics(y: np.ndarray, p: np.ndarray, classes: list[str]) -> dict[str, float]:
    out = {}
    for k, c in enumerate(classes):
        out[f"auroc_{c}"] = roc_auc_score(y[:, k], p[:, k])
        out[f"auprc_{c}"] = average_precision_score(y[:, k], p[:, k])
    out["auroc_macro"] = float(np.mean([out[f"auroc_{c}"] for c in classes]))
    out["auprc_macro"] = float(np.mean([out[f"auprc_{c}"] for c in classes]))
    out["brier_macro"] = float(np.mean((p - y) ** 2))
    return out


def bootstrap_metrics(y: np.ndarray, p: np.ndarray, groups: np.ndarray, classes: list[str],
                      n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> pd.DataFrame:
    """Point estimate + percentile CI for every metric in per_class_metrics.

    groups: patient id per row (cluster bootstrap). Returns DataFrame indexed by metric.
    """
    rng = np.random.default_rng(seed)
    point = per_class_metrics(y, p, classes)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    boots = {k: [] for k in point}
    for _ in range(n_boot):
        pick = rng.integers(len(uniq), size=len(uniq))
        idx = np.concatenate([members[g] for g in pick])
        yb, pb = y[idx], p[idx]
        if (yb.sum(0) == 0).any() or (yb.sum(0) == len(yb)).any():
            continue
        for k, v in per_class_metrics(yb, pb, classes).items():
            boots[k].append(v)
    rows = []
    for k, v in point.items():
        b = np.asarray(boots[k])
        rows.append({"metric": k, "estimate": v,
                     "ci_low": np.quantile(b, alpha / 2), "ci_high": np.quantile(b, 1 - alpha / 2),
                     "n_boot": len(b)})
    return pd.DataFrame(rows).set_index("metric")


def format_ci(df: pd.DataFrame, metric: str, digits: int = 3) -> str:
    r = df.loc[metric]
    return f"{r.estimate:.{digits}f} [{r.ci_low:.{digits}f}, {r.ci_high:.{digits}f}]"
