"""Per-lead amplitude features that HuBERT-ECG's min-max preprocessing removes."""
from __future__ import annotations

import numpy as np


def lead_log_amplitudes(X, batch: int = 2000, eps: float = 1e-3) -> np.ndarray:
    """(N, 12, T) signals in mV (memmap OK) -> (N, 12) log peak-to-peak amplitude per lead."""
    out = np.zeros((len(X), X.shape[1]), np.float32)
    for i in range(0, len(X), batch):
        x = np.asarray(X[i:i + batch], np.float32)
        out[i:i + batch] = np.log(x.max(-1) - x.min(-1) + eps)
    return out
