"""Quality-aware conformal prediction with an input guard (Phase 7b, trust layer).

Output per record: either RE-RECORD (the input guard fired: a flat lead, i.e. a disconnected
electrode), or for each class one of {absent}, {present}, {absent, present} (= "unsure").

Thresholds are label-conditional (one per class and true label, so present diseases are covered
at 1 - alpha) and Mondrian over bins of a label-free signal-quality score. Calibration uses fold 9
plus noise-augmented copies of fold 9, so the noisier bins have calibration records whose score
distribution matches noisy inputs. The guarantee within a bin needs the test record to be
exchangeable with that bin's calibration records: it is exact for clean data and an approximation
for real-world noise, which is why it is evaluated on corruption types never used to calibrate.
"""
from __future__ import annotations

import numpy as np

from ecgcp.eval import conformal as cf


class QualityBins:
    """Equal-mass bins of the quality score, cut points from the calibration pool only."""

    def __init__(self, n_bins: int):
        self.n_bins = n_bins

    def fit(self, q_cal: np.ndarray):
        self.cuts_ = np.quantile(q_cal, np.linspace(0, 1, self.n_bins + 1)[1:-1])
        return self

    def transform(self, q: np.ndarray) -> np.ndarray:
        return np.digitize(q, self.cuts_).astype(str)


def guard(n_flat: np.ndarray) -> np.ndarray:
    """True = refuse to predict and ask for a re-recording (at least one flat lead)."""
    return np.asarray(n_flat) >= 1


class QualityAwareConformal:
    def __init__(self, alpha: float, n_bins: int | None):
        self.alpha, self.n_bins = alpha, n_bins

    def fit(self, logits, Y, q):
        self.K_ = Y.shape[1]
        if self.n_bins:
            self.bins_ = QualityBins(self.n_bins).fit(q)
            g = self.bins_.transform(q)
        else:
            g = None
        self.qmap_ = cf.fit_label_conditional(logits, Y, self.alpha, g)
        return self

    def predict(self, logits, q, n_flat=None):
        """Returns (sets (N, K, 2), abstain (N,))."""
        g = self.bins_.transform(q) if self.n_bins else None
        q0, q1 = cf.label_conditional_q(self.qmap_, g, len(logits), self.K_)
        sets = cf.predict_sets(logits, q0, q1)
        abstain = guard(n_flat) if n_flat is not None else np.zeros(len(logits), bool)
        return sets, abstain
