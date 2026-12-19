"""Phase 7b: exact TreeSHAP for LightGBM on the same record-class pairs as scripts/70.

Usage: uv run python scripts/71_lgbm_shap.py   (own process: LightGBM and torch can't share one on macOS)
The Phase 1 model is refit with its deterministic config and checked against the saved test logits.
Output: data/processed/attr/lgbm_shap.npz (contrib (N, F) for the pair's class, bias (N,), logit (N,)).
"""
import json

import numpy as np
import pandas as pd

from ecgcp.data.splits import load_meta, split_frames
from ecgcp.eval.predictions import load_predictions
from ecgcp.models.lgbm import OVRLightGBM
from ecgcp.utils.common import load_config, resolve, set_seed


def main():
    scfg = load_config("configs/saliency.yaml")
    cfg = load_config("configs/lgbm.yaml")
    dcfg = load_config(cfg["data_config"])
    set_seed(cfg["seed"])
    C = dcfg["classes"]
    fpath = resolve(cfg["features_path"])
    F = np.load(fpath)
    names = json.load(open(fpath.with_name(fpath.stem + "_columns.json")))
    S = split_frames(load_meta(dcfg), dcfg, es_fold=cfg["early_stopping_fold"])
    xy = lambda df: (F[df.row.values], df[C].values.astype(np.float32))
    m = OVRLightGBM(cfg["lgbm_params"], cfg["max_rounds"], cfg["early_stopping_rounds"], cfg["eval_metric"], cfg["seed"])
    m.fit(*xy(S["train_inner"]), *xy(S["dev"]), *xy(S["train"]), feature_names=names)

    out = resolve(scfg["out_dir"])
    pairs = pd.read_csv(out / "pairs.csv")
    saved, _, _ = load_predictions("lgbm", "test", C)
    Xp = F[pairs.row.values]
    contrib = np.zeros((len(pairs), len(names))); bias = np.zeros(len(pairs)); logit = np.zeros(len(pairs))
    for k in range(len(C)):
        idx = np.flatnonzero(pairs.class_idx.values == k)
        pc = m.boosters[k].predict(Xp[idx], pred_contrib=True)
        contrib[idx], bias[idx] = pc[:, :-1], pc[:, -1]
        logit[idx] = m.boosters[k].predict(Xp[idx], raw_score=True)
    ref = saved.loc[pairs.ecg_id, [f"logit_{c}" for c in C]].values[np.arange(len(pairs)), pairs.class_idx]
    print(f"refit vs saved logits max |diff| {np.abs(logit - ref).max():.2e}; "
          f"SHAP additivity max |sum + bias - logit| {np.abs(contrib.sum(1) + bias - logit).max():.2e}")
    assert np.abs(logit - ref).max() < 1e-6 and np.abs(contrib.sum(1) + bias - logit).max() < 1e-6
    np.savez_compressed(out / "lgbm_shap.npz", contrib=contrib, bias=bias, logit=logit, names=np.array(names))


if __name__ == "__main__":
    main()
