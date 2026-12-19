"""Phase 1b: one-vs-rest LightGBM on handcrafted features.

Usage: uv run python scripts/12_train_lgbm.py --config configs/lgbm.yaml
Protocol: early stopping on fold 8 (inner dev) -> refit on folds 1-8 -> predict folds 9, 10.
No scaler is needed (trees). Nothing is fit on fold 9 or 10.
Outputs:
  results/predictions/lgbm_{val,test}.csv       per-record logits/probabilities
  results/tables/phase1_lgbm_metrics.csv        test metrics with patient-level bootstrap CIs
  results/figures/phase1_lgbm_importance.{pdf,png}
  results/runs/runs.csv                          run log
"""
import argparse
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecgcp.data.splits import load_meta, split_frames
from ecgcp.eval.metrics import bootstrap_metrics, format_ci, per_class_metrics
from ecgcp.eval.plotting import CLASS_COLORS, savefig, set_style
from ecgcp.eval.predictions import save_predictions
from ecgcp.models.lgbm import OVRLightGBM
from ecgcp.utils.common import load_config, log_run, resolve, set_seed

NAME = "lgbm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lgbm.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(cfg["data_config"])
    set_seed(cfg["seed"])
    C = dcfg["classes"]
    fpath = resolve(cfg["features_path"])
    F = np.load(fpath)
    fnames = json.load(open(fpath.with_name(fpath.stem + "_columns.json")))
    meta = load_meta(dcfg)
    S = split_frames(meta, dcfg, es_fold=cfg["early_stopping_fold"])
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not set(S[a].patient_id) & set(S[b].patient_id), f"patient overlap {a}/{b}"

    def xy(df):
        return F[df.row.values], df[C].values.astype(np.float32)

    t0 = time.time()
    model = OVRLightGBM(cfg["lgbm_params"], cfg["max_rounds"], cfg["early_stopping_rounds"],
                        cfg["eval_metric"], cfg["seed"])
    Xi, Yi = xy(S["train_inner"])
    Xd, Yd = xy(S["dev"])
    Xa, Ya = xy(S["train"]) if cfg["refit_on_all_train"] else (None, None)
    model.fit(Xi, Yi, Xd, Yd, Xa, Ya, feature_names=fnames)
    train_s = time.time() - t0
    print("best iterations (fold 8):", dict(zip(C, model.best_iters)), f"| train {train_s:.0f}s")

    results = {}
    for split in ["val", "test"]:
        Xs, Ys = xy(S[split])
        L = model.predict_logits(Xs)
        save_predictions(NAME, split, S[split], L, C)
        results[split] = (Ys, 1 / (1 + np.exp(-L)))
    m_val = per_class_metrics(*results["val"], C)
    Yt, Pt = results["test"]
    bs = bootstrap_metrics(Yt, Pt, S["test"].patient_id.values, C,
                           n_boot=cfg["bootstrap"]["n_boot"], seed=cfg["seed"])
    bs.insert(0, "model", NAME)
    tab = resolve("results/tables")
    bs.round(4).to_csv(tab / "phase1_lgbm_metrics.csv")

    print("\nTEST (fold 10), patient-level bootstrap 95% CI")
    for c in C + ["macro"]:
        print(f"  {c:6s} AUROC {format_ci(bs, f'auroc_{c}')}   AUPRC {format_ci(bs, f'auprc_{c}')}")
    print(f"  Brier (macro) {format_ci(bs, 'brier_macro')}")
    print(f"VAL (fold 9) macro AUROC {m_val['auroc_macro']:.3f}  AUPRC {m_val['auprc_macro']:.3f}")

    # Feature importance: gain, normalised per class, top 20 by mean
    imp = model.feature_importance("gain")
    imp = imp / imp.sum(0, keepdims=True)
    order = np.argsort(-imp.mean(1))[:20][::-1]
    pd.DataFrame(imp, index=fnames, columns=C).to_csv(tab / "phase1_lgbm_importance.csv")
    set_style()
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    left = np.zeros(len(order))
    for k, c in enumerate(C):
        v = imp[order, k] / len(C)
        ax.barh(np.arange(len(order)), v, left=left, color=CLASS_COLORS[c], label=c,
                edgecolor="white", linewidth=0.5)
        left += v
    ax.set_yticks(range(len(order)), [fnames[i] for i in order], fontsize=6.5)
    ax.set_xlabel("Mean normalised gain (stacked by class)")
    ax.legend(loc="lower right", ncol=1)
    ax.grid(axis="y", visible=False)
    ax.set_title("LightGBM: top-20 features")
    savefig(fig, "phase1_lgbm_importance")

    log_run(NAME, cfg, {**{f"test_{k}": round(v, 4) for k, v in bs.estimate.items()},
                        **{f"val_{k}": round(v, 4) for k, v in m_val.items()},
                        "best_iters": model.best_iters, "train_seconds": round(train_s, 1)},
            seed=cfg["seed"])


if __name__ == "__main__":
    main()
