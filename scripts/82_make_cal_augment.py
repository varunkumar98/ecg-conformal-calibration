"""Phase 7b-3: noise-augmented calibration copies of fold 9 (never fold 10).

Usage: uv run python scripts/82_make_cal_augment.py
Writes data/processed/quality/cal/{clean,aug0,aug1}.npy (fold-9 rows, float16) + rows.npy and
snr.npy (per-record SNR of each copy). Gaussian noise only: baseline wander, lead-off and real
technician-flagged noise stay unseen so they can test generalization.
"""
import numpy as np

from ecgcp.data import corruptions as cr
from ecgcp.data.memmap import open_signals
from ecgcp.data.splits import load_meta, split_frames
from ecgcp.utils.common import load_config, resolve


def main():
    cfg = load_config("configs/trust.yaml")
    dcfg = load_config(cfg["data_config"])
    val = split_frames(load_meta(dcfg), dcfg)["val"]
    assert set(val.strat_fold) == set(dcfg["splits"]["val_folds"]) and 10 not in set(val.strat_fold)
    rows = np.sort(val.row.values)
    X = np.asarray(open_signals(resolve(cfg["signals_path"]))[rows], np.float32)
    out = resolve(cfg["out_dir"]) / "cal"; out.mkdir(parents=True, exist_ok=True)
    np.save(out / "rows.npy", rows)
    np.save(out / "clean.npy", X.astype(np.float16))
    lo, hi = cfg["augment"]["snr_db_range"]
    snr = {}
    for c in range(cfg["augment"]["copies"]):
        rng = np.random.default_rng([cfg["seed"], 1000 + c])         # streams distinct from Phase 6 (seed, index<19)
        s = rng.uniform(lo, hi, len(rows))
        y = cr.gaussian_noise(X, s[:, None, None], rng)
        np.save(out / f"aug{c}.npy", y.astype(np.float16)); snr[f"aug{c}"] = s
        meas = 10 * np.log10(X.var(-1).mean(-1) / (y - X).var(-1).mean(-1))
        print(f"aug{c}: target SNR {s.mean():.1f} dB mean; measured-vs-target median |error| {np.median(np.abs(meas - s)):.2f} dB")
    np.savez(out / "snr.npz", **snr)


if __name__ == "__main__":
    main()
