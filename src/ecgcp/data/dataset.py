"""PyTorch dataset over the float16 signal memmap (never materialises the full array)."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class ECGMemmap(Dataset):
    """Returns (x, y) with x = per-lead standardized float32 (12, T), y = multi-hot float32.

    mean/std must come from the TRAINING folds only. `transform` is an optional callable
    applied to the raw-mV numpy record before standardization (used for test-time
    corruptions in Phase 6; no training augmentation is used, to keep RQ4 fair).
    """

    def __init__(self, X: np.ndarray, rows: np.ndarray, Y: np.ndarray | None,
                 mean: np.ndarray, std: np.ndarray, transform=None):
        self.X, self.rows = X, np.asarray(rows)
        self.Y = None if Y is None else np.asarray(Y, dtype=np.float32)
        self.mean = mean.astype(np.float32)[:, None]
        self.std = std.astype(np.float32)[:, None]
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        x = self.X[self.rows[i]].astype(np.float32)
        if self.transform is not None:
            x = self.transform(x).astype(np.float32)
        x = (x - self.mean) / self.std
        y = np.zeros(0, np.float32) if self.Y is None else self.Y[i]
        return torch.from_numpy(x), torch.from_numpy(y)
