"""Phase 1a: extract handcrafted features for ALL records (clean signals) once.

Usage: uv run python scripts/11_extract_features.py --config configs/lgbm.yaml
Output: data/processed/features_nk.npy (N, F) float32, row order = meta.row,
        data/processed/features_nk_columns.json
Feature extraction is unsupervised and per-record (no fitting), so computing it on all
folds introduces no leakage.
"""
import argparse
import json
import resource
import time

import numpy as np

from ecgcp.features.handcrafted import extract_all, feature_names
from ecgcp.utils.common import load_config, resolve, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lgbm.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(cfg["data_config"])
    set_seed(cfg["seed"])
    proc = resolve(dcfg["processed_dir"])
    X_path = proc / "X100_f16.npy"
    n = np.load(X_path, mmap_mode="r").shape[0]
    t0 = time.time()
    F = extract_all(X_path, np.arange(n), fs=dcfg["sampling_rate"], n_jobs=cfg["n_jobs"])
    out = resolve(cfg["features_path"])
    np.save(out, F)
    names = feature_names()
    with open(out.with_name(out.stem + "_columns.json"), "w") as f:
        json.dump(names, f)
    nan_frac = np.isnan(F).mean(0)
    print(f"features {F.shape} in {time.time() - t0:.0f}s; "
          f"peak RSS (main) {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.0f} MB")
    print(f"R-peak detection ok: {F[:, names.index('ok')].mean():.4f}")
    print("ref lead counts:", dict(zip(*np.unique(F[:, names.index('ref_lead')], return_counts=True))))
    worst = np.argsort(-nan_frac)[:8]
    print("highest NaN fraction:", {names[i]: round(float(nan_frac[i]), 4) for i in worst})


if __name__ == "__main__":
    main()
