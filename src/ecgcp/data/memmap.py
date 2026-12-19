"""Write/read PTB-XL signals as a float16 (N, 12, T) memmap, channels-first, raw mV."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import wfdb
from tqdm import tqdm

from .labels import LEADS


def write_signal_memmap(meta, raw_dir: str | Path, out_path: str | Path,
                        n_samples: int = 1000, dtype=np.float16) -> dict:
    """Read each record once (float64, one record at a time) and write to an .npy memmap.

    Returns a report dict with float16 quantization error and data sanity counts.
    Peak RAM is one record plus OS page cache for the memmap.
    """
    raw_dir, out_path = Path(raw_dir), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    N = len(meta)
    X = np.lib.format.open_memmap(out_path, mode="w+", dtype=dtype, shape=(N, 12, n_samples))
    max_abs_err, sum_sq_err, n_vals = 0.0, 0.0, 0
    max_abs_val, n_nan, bad_leads = 0.0, 0, 0
    for i, fn in enumerate(tqdm(meta["filename_lr"].values, desc="records", mininterval=5)):
        sig, fields = wfdb.rdsamp(str(raw_dir / fn))
        assert sig.shape == (n_samples, 12), (fn, sig.shape)
        if [s.upper() for s in fields["sig_name"]] != LEADS:
            bad_leads += 1
        n_nan += int(np.isnan(sig).sum())
        x16 = sig.T.astype(dtype)
        err = np.abs(x16.astype(np.float64) - sig.T)
        max_abs_err = max(max_abs_err, float(np.nanmax(err)))
        sum_sq_err += float(np.nansum(err ** 2))
        n_vals += sig.size
        max_abs_val = max(max_abs_val, float(np.nanmax(np.abs(sig))))
        X[i] = x16
    X.flush()
    del X
    return {"n_records": N, "shape": [N, 12, n_samples], "dtype": str(np.dtype(dtype)),
            "f16_max_abs_err_mV": max_abs_err,
            "f16_rmse_mV": (sum_sq_err / n_vals) ** 0.5,
            "max_abs_signal_mV": max_abs_val, "n_nan": n_nan,
            "n_records_lead_order_mismatch": bad_leads, "lead_order": LEADS,
            "bytes_on_disk": out_path.stat().st_size}


def open_signals(path: str | Path) -> np.ndarray:
    """Open the signal array read-only without loading it into RAM."""
    return np.load(path, mmap_mode="r")
