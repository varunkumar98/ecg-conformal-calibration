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


def paired_bootstrap_delta(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, groups: np.ndarray,
                           classes: list[str], n_boot: int = 1000, seed: int = 0,
                           alpha: float = 0.05) -> pd.DataFrame:
    """AUROC(a) - AUROC(b) on the same records, with a paired patient-level bootstrap.

    Both models are scored on the identical resample each round, so the CI reflects the
    difference itself (models are correlated through shared test records). p_two_sided is
    the bootstrap two-sided p-value for delta = 0 (2 * min tail share, floored at 1/n_boot).
    """
    rng = np.random.default_rng(seed)
    keys = [f"auroc_{c}" for c in classes] + ["auroc_macro"]

    def deltas(idx):
        ma, mb = per_class_metrics(y[idx], p_a[idx], classes), per_class_metrics(y[idx], p_b[idx], classes)
        return [ma[k] - mb[k] for k in keys]

    point = deltas(np.arange(len(y)))
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(len(uniq), size=len(uniq))])
        yb = y[idx]
        if (yb.sum(0) == 0).any() or (yb.sum(0) == len(yb)).any():
            continue
        boots.append(deltas(idx))
    b = np.asarray(boots)
    rows = []
    for j, k in enumerate(keys):
        tail = min((b[:, j] <= 0).mean(), (b[:, j] >= 0).mean())
        rows.append({"metric": k.replace("auroc_", "delta_auroc_"), "estimate": point[j],
                     "ci_low": np.quantile(b[:, j], alpha / 2), "ci_high": np.quantile(b[:, j], 1 - alpha / 2),
                     "p_two_sided": max(2 * tail, 1 / len(b)), "n_boot": len(b)})
    return pd.DataFrame(rows).set_index("metric")
