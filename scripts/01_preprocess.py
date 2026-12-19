"""Phase 0: verify download, build labels/metadata, write float16 signal memmap.

Usage: uv run python scripts/01_preprocess.py --config configs/data.yaml
Outputs (data/processed/):
  X100_f16.npy   (N, 12, 1000) float16, raw mV, row order = meta.row
  meta.csv       one row per record (ALL records; use `split` / `has_label` to filter)
  preprocess_report.json
"""
import argparse
import json
import resource
import time

import numpy as np

from ecgcp.data.integrity import verify_sha256
from ecgcp.data.labels import assign_split, build_metadata
from ecgcp.data.memmap import write_signal_memmap
from ecgcp.utils.common import load_config, resolve, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--skip-sha", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    raw, out = resolve(cfg["raw_dir"]), resolve(cfg["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    report = {"config": cfg}
    t0 = time.time()

    if not args.skip_sha:
        sha = verify_sha256(raw)
        print("SHA256:", {k: v for k, v in sha.items() if k.startswith("n_")})
        assert sha["n_missing"] == 0 and sha["n_mismatched"] == 0, sha
        report["sha256"] = sha

    meta = build_metadata(raw, cfg["classes"], cfg["min_likelihood"], cfg["age_cap"],
                          cfg["age_bins"], cfg["age_labels"])
    meta["split"] = assign_split(meta, cfg["splits"])
    meta["has_label"] = meta["n_labels"] > 0
    meta["use"] = meta["has_label"] if cfg["drop_unlabeled"] else True
    meta.to_csv(out / "meta.csv")
    print(f"meta: {len(meta)} records, {meta.patient_id.nunique()} patients, "
          f"{(~meta.has_label).sum()} without superclass")

    report["memmap"] = write_signal_memmap(meta, raw, out / "X100_f16.npy",
                                           cfg["n_samples"], np.dtype(cfg["dtype"]))
    report["runtime_s"] = round(time.time() - t0, 1)
    # ru_maxrss is bytes on macOS
    report["peak_rss_MB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)
    with open(out / "preprocess_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps({k: v for k, v in report.items() if k != "config"}, indent=2, default=str))


if __name__ == "__main__":
    main()
