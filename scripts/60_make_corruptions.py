"""Phase 6a: write one corrupted copy of the test fold per setting.

Usage: uv run python scripts/60_make_corruptions.py [--config configs/corruptions.yaml]
Output: data/processed/corrupted/<setting>.npy, (n_test, 12, 1000) float16, rows in the order of
        data/processed/corrupted/rows.npy (indices into X100_f16.npy / meta.csv, i.e. fold 10).
"""
import argparse

import numpy as np

from ecgcp.data import corruptions as cr
from ecgcp.data.memmap import open_signals
from ecgcp.data.splits import load_meta, split_frames
from ecgcp.utils.common import load_config, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/corruptions.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(cfg["data_config"])
    test = split_frames(load_meta(dcfg), dcfg)["test"]
    rows = np.sort(test.row.values)
    assert set(load_meta(dcfg).loc[load_meta(dcfg).row.isin(rows), "strat_fold"]) == set(dcfg["splits"]["test_folds"])
    X = np.asarray(open_signals(resolve(cfg["signals_path"]))[rows], np.float32)
    out = resolve(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    np.save(out / "rows.npy", rows)
    for i, s in enumerate(cr.settings(cfg)):
        y = cr.apply(X, s, cfg["fs"], cfg["seed"], i)
        assert np.isfinite(y).all() and np.abs(y).max() < 6e4, s["name"]
        np.save(out / f"{s['name']}.npy", y.astype(np.float16))
        print(f"{s['name']:14s} max|x| {np.abs(y).max():6.2f} mV  rms change {np.sqrt(((y - X) ** 2).mean()):.3f} mV")


if __name__ == "__main__":
    main()
