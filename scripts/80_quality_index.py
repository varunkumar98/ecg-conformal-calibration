"""Phase 7b-1: label-free signal quality index (SQI), fit on folds 1-8 to technician annotations.

Usage: uv run python scripts/80_quality_index.py
Sanity checks (printed and saved):
  - AUROC on the test fold against each technician quality flag (never seen for fold 10)
  - monotone response to synthetic Gaussian noise and baseline wander (never used to fit)
  - flat-lead detection on the Phase 6 zeroed-lead sets, and false flats on clean records
Output: data/processed/quality/sqi_all.npz (score, features for all records),
        data/processed/quality/sqi_corrupt.npz (score per Phase 6 test setting),
        results/tables/trust_sqi_checks.csv
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ecgcp.data import corruptions as cr
from ecgcp.data.memmap import open_signals
from ecgcp.data.splits import load_meta, split_frames
from ecgcp.quality import sqi
from ecgcp.utils.common import load_config, resolve


def main():
    cfg = load_config("configs/trust.yaml")
    dcfg = load_config(cfg["data_config"])
    meta = load_meta(dcfg)
    S = split_frames(meta, dcfg)
    out = resolve(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    X = open_signals(resolve(cfg["signals_path"]))
    D, F, names = sqi.compute(X, fs=cfg["fs"])
    flags = cfg["quality_flags"]
    y_any = meta.set_index("row").loc[np.arange(len(X)), flags].astype(bool).any(axis=1).values

    tr = S["train"].row.values
    Z = sqi.model_inputs(D)
    qm = sqi.QualityModel(cfg["seed"]).fit(Z[tr], y_any[tr])
    score = qm.score(Z)
    pickle.dump(qm, open(out / "quality_model.pkl", "wb"))
    np.savez(out / "sqi_all.npz", score=score, F=F, names=np.array(names), n_flat=D[..., 4].sum(1))
    from sklearn.metrics import roc_auc_score as _a
    print(f"quality model AUROC (any flag): train {_a(y_any[tr], score[tr]):.3f}, fold 9 {_a(y_any[S['val'].row.values], score[S['val'].row.values]):.3f}")

    rows = []
    te = S["test"]
    for f in flags + ["any"]:
        y = y_any[te.row.values] if f == "any" else te[f].astype(bool).values
        if y.sum() >= 5:
            a = roc_auc_score(y, score[te.row.values])
            rows.append({"check": f"test_auroc_{f}", "value": a, "n_pos": int(y.sum())})
            print(f"test AUROC vs technician flag {f:24s} {a:.3f}  (n = {y.sum()})")
        else:
            rows.append({"check": f"test_auroc_{f}", "value": np.nan, "n_pos": int(y.sum())})
            print(f"test: {f} has only {y.sum()} flagged records; AUROC not reported")

    # response to Phase 6 synthetic corruptions (never used to fit)
    ccfg = load_config("configs/corruptions.yaml")
    cdir = resolve(ccfg["out_dir"])
    assert np.array_equal(np.load(cdir / "rows.npy"), np.sort(te.row.values))
    cs = {}
    for s in cr.settings(ccfg):
        Dc, Fc, _ = sqi.compute(np.load(cdir / f"{s['name']}.npy", mmap_mode="r"), fs=cfg["fs"])
        cs[s["name"]] = qm.score(sqi.model_inputs(Dc))
        cs[s["name"] + "__nflat"] = Dc[..., 4].sum(1)
    np.savez(out / "sqi_corrupt.npz", **cs)
    clean = cs["clean"]
    print("mean SQI score (higher = worse) and share of records scored worse than their clean copy:")
    for s in cr.settings(ccfg):
        if s["kind"] in ("noise", "wander", "clean"):
            v = cs[s["name"]]
            print(f"  {s['name']:14s} {v.mean():+.2f}   worse than clean: {(v > clean).mean():.1%}")
            rows.append({"check": f"mean_score_{s['name']}", "value": v.mean()})
            rows.append({"check": f"worse_than_clean_{s['name']}", "value": (v > clean).mean()})
    order = [cs[f"noise_snr{x:g}"].mean() for x in ccfg["noise_snr_db"]]
    mono = all(np.diff([clean.mean()] + order) > 0)
    print(f"  monotone in noise level: {mono}")
    rows.append({"check": "monotone_in_snr", "value": float(mono)})
    det = np.mean([(cs[f"zero_{l}__nflat"] >= 1).mean() for l in ccfg["zero_leads"]])
    false_flat = (cs["clean__nflat"] >= 1).mean()
    all_flat = (D[..., 4].sum(1) >= 1).mean()
    print(f"flat-lead detection on zeroed-lead sets {det:.1%}; clean test records with a flat lead {false_flat:.2%}; "
          f"all PTB-XL records {all_flat:.2%}")
    rows += [{"check": "flat_detect_rate_zero_lead", "value": det}, {"check": "flat_rate_clean_test", "value": false_flat},
             {"check": "flat_rate_all_records", "value": all_flat}]
    pd.DataFrame(rows).to_csv(resolve("results/tables/trust_sqi_checks.csv"), index=False)


if __name__ == "__main__":
    main()
