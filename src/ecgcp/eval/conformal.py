"""Split and Mondrian conformal prediction for multi-label sigmoid outputs.

Each class c is a binary problem with candidate labels {0, 1}. Nonconformity score of label y
for logit z (LAC / "1 - p_y" score, written in logit space for numerical stability):

    s(z, y) = -(2y - 1) * z        (monotone in 1 - p_y)

Prediction set C_c(x) = {y in {0,1} : s(z_c, y) <= q_c}, which may be {0}, {1}, {0,1}
(ambiguous) or {} (empty). With q_c the ceil((n+1)(1-alpha))-th smallest calibration score,
P(y_c in C_c(x)) >= 1 - alpha for exchangeable calibration/test data (marginal coverage).

Mondrian: one q per (group, class), computed from that group's calibration records, which
gives the guarantee within every group. Joint: a single q on max_c s(z_c, y_c), which gives
P(all K labels covered) >= 1 - alpha.

Invariance: a per-class temperature maps z -> z / T_c, which rescales both labels' scores
by the same positive factor, so the per-class sets (marginal and Mondrian) are unchanged by
temperature scaling. The joint max-score sets are NOT: different T_c change which class
attains the max. Joint sets are therefore always built from raw logits.
"""
from __future__ import annotations

import numpy as np


def scores(logits: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """(N, K) logits and binary labels -> (N, K) nonconformity of the true label."""
    return -(2 * Y - 1) * logits


def conformal_quantile(s: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected quantile; +inf if the calibration set is too small."""
    s = np.sort(np.asarray(s, float))
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return float(s[k - 1]) if k <= len(s) else np.inf


def predict_sets(logits: np.ndarray, q: np.ndarray, q1: np.ndarray | None = None) -> np.ndarray:
    """(N, K) logits -> (N, K, 2) bool: [label 0 in set, label 1 in set].

    q (broadcastable to (N, K)) thresholds label 0, and label 1 too unless a separate q1 is
    given (label-conditional conformal uses one threshold per candidate label).
    """
    q0 = np.broadcast_to(q, logits.shape)
    q1 = q0 if q1 is None else np.broadcast_to(q1, logits.shape)
    return np.stack([logits <= q0, -logits <= q1], axis=-1)


def fit_marginal(logits_cal, Y_cal, alpha):
    s = scores(logits_cal, Y_cal)
    return np.array([conformal_quantile(s[:, k], alpha) for k in range(s.shape[1])])


def fit_mondrian(logits_cal, Y_cal, groups_cal, alpha) -> dict:
    """{group: (K,) quantiles} from each group's own calibration records."""
    s = scores(logits_cal, Y_cal)
    return {g: np.array([conformal_quantile(s[groups_cal == g, k], alpha) for k in range(s.shape[1])])
            for g in np.unique(groups_cal)}


def mondrian_q(qmap: dict, groups: np.ndarray, K: int) -> np.ndarray:
    missing = set(np.unique(groups)) - set(qmap)
    assert not missing, f"test groups without calibration data: {missing}"
    return np.stack([qmap[g] for g in groups]) if len(groups) else np.zeros((0, K))


def fit_label_conditional(logits_cal, Y_cal, alpha, groups_cal=None) -> dict:
    """Label-conditional (Vovk) Mondrian: one quantile per (group, class, true label).

    Guarantees P(y in C | y = l, group = g) >= 1 - alpha for l in {0, 1}, i.e. coverage among
    positives (a sensitivity-type guarantee) as well as among negatives. Returns
    {group: (q0 (K,), q1 (K,))}; a single group "all" if groups_cal is None. A cell with fewer
    than ceil(1/alpha) - 1 calibration records gets q = +inf (label always included: valid but
    uninformative).
    """
    s = scores(logits_cal, Y_cal)
    groups_cal = np.full(len(s), "all") if groups_cal is None else groups_cal
    out = {}
    for g in np.unique(groups_cal):
        gm = groups_cal == g
        q = [np.array([conformal_quantile(s[gm & (Y_cal[:, k] == l), k], alpha) for k in range(s.shape[1])])
             for l in (0, 1)]
        out[g] = (q[0], q[1])
    return out


def label_conditional_q(qmap: dict, groups: np.ndarray | None, n: int, K: int):
    if groups is None:
        q0, q1 = qmap["all"]
        return np.broadcast_to(q0, (n, K)), np.broadcast_to(q1, (n, K))
    missing = set(np.unique(groups)) - set(qmap)
    assert not missing, f"test groups without calibration data: {missing}"
    return np.stack([qmap[g][0] for g in groups]), np.stack([qmap[g][1] for g in groups])


def fit_joint(logits_cal, Y_cal, alpha) -> float:
    return conformal_quantile(scores(logits_cal, Y_cal).max(axis=1), alpha)


def set_stats(sets: np.ndarray, Y: np.ndarray) -> dict[str, np.ndarray]:
    """Per-record, per-class indicators (N, K): covered, ambiguous, empty, size; plus joint coverage (N,)."""
    covered = np.where(Y == 1, sets[..., 1], sets[..., 0])
    size = sets.sum(-1)
    return {"covered": covered, "ambiguous": size == 2, "empty": size == 0, "size": size,
            "joint_covered": covered.all(axis=1)}


def patient_bootstrap_weights(patients: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, N) record weights = multiplicity of each record's patient in a cluster resample."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(patients, return_inverse=True)
    counts = np.stack([np.bincount(rng.integers(len(uniq), size=len(uniq)), minlength=len(uniq))
                       for _ in range(n_boot)])
    return counts[:, inv].astype(np.float64)


def weighted_mean_ci(x: np.ndarray, W: np.ndarray, mask=None, alpha=0.05):
    """Mean of x (N,) or (N, K) over rows in mask, with percentile CI from bootstrap weights W."""
    m = np.ones(len(x), bool) if mask is None else mask
    xm, Wm = x[m].astype(float), W[:, m]
    est = xm.mean(0)
    den = Wm.sum(1, keepdims=True)
    den[den == 0] = np.nan
    boot = (Wm @ xm) / den if xm.ndim == 2 else (Wm @ xm)[:, None] / den
    boot = boot if xm.ndim == 2 else boot[:, 0]
    lo, hi = np.nanquantile(boot, [alpha / 2, 1 - alpha / 2], axis=0)
    return est, lo, hi


def weighted_auroc_boot(y: np.ndarray, s: np.ndarray, W: np.ndarray) -> np.ndarray:
    """AUROC under each row of bootstrap weights W (B, N), exact with ties (Mann-Whitney):
    sum_pos w_i * (negative weight below s_i + 0.5 * tied negative weight) / (W_pos * W_neg)."""
    o = np.argsort(s, kind="mergesort")
    s, y, W = s[o], y[o].astype(bool), W[:, o]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    gid = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(s)]))
    neg_g = np.add.reduceat(W * ~y, starts, axis=1)             # (B, n_groups) negative weight per tie group
    below = np.cumsum(neg_g, axis=1) - neg_g
    credit = below[:, gid] + 0.5 * neg_g[:, gid]                 # (B, N)
    wp = W * y
    return (wp * credit).sum(1) / (wp.sum(1) * (W * ~y).sum(1))


def weighted_ece_boot(y: np.ndarray, p: np.ndarray, W: np.ndarray, n_bins: int = 15) -> np.ndarray:
    """Equal-width-bin ECE under each row of bootstrap weights W (B, N)."""
    idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    oh = np.eye(n_bins)[idx]                                     # (N, bins)
    n, sy, sp = W @ oh, W @ (oh * y[:, None]), W @ (oh * p[:, None])
    return np.abs(sy - sp).sum(1) / n.sum(1)
