"""Phase 3b: linear probe on frozen HuBERT-ECG embeddings.

Usage: uv run python scripts/31_train_probe.py [--config configs/hubert.yaml]
       uv run python scripts/31_train_probe.py --with-amplitudes    # "hubert_amp" variant
The --with-amplitudes variant appends the 12 per-lead log peak-to-peak amplitudes (raw mV,
which HuBERT-ECG's min-max preprocessing discards) to the embedding. Its layer is fixed to the
one the embedding-only probe selected on fold 8; only C is re-selected on fold 8.
Protocol (same as LightGBM): standardizer + probe fit on folds 1-7, layer and C chosen
by fold-8 macro AUROC; then standardizer + probe refit on folds 1-8 with that (layer, C)
and used to predict fold 9 (calibration set) and fold 10 (test). Nothing is fit on 9/10.
Outputs:
  results/predictions/hubert_{val,test}.csv
  results/tables/phase3_hubert_metrics.csv       test metrics, patient-level bootstrap CIs
  results/tables/phase3_hubert_layer_grid.csv    fold-8 AUROC for every (layer, C)
  results/figures/phase3_hubert_layers.{pdf,png}
"""
import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecgcp.data.splits import load_meta, split_frames
from ecgcp.eval.metrics import bootstrap_metrics, format_ci, per_class_metrics
from ecgcp.eval.plotting import PALETTE, savefig, set_style
from ecgcp.eval.predictions import save_predictions
from ecgcp.features.amplitude import lead_log_amplitudes
from ecgcp.data.memmap import open_signals
from ecgcp.models.linear_probe import LinearProbe, Standardizer
from ecgcp.utils.common import load_config, log_run, resolve, set_seed

BASE = "hubert"


def plot_layers(grid: pd.DataFrame) -> None:
    """Fold-8 macro AUROC by layer (best C per layer); selected layer ringed."""
    per_layer = grid.loc[grid.groupby("layer").auroc_macro.idxmax()]
    sel = grid.loc[grid.auroc_macro.idxmax()]
    n_layers = int(grid.layer.max()) + 1
    set_style()
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.plot(per_layer.layer, per_layer.auroc_macro, color=PALETTE[7], lw=2, marker="o", ms=4)
    ax.plot([sel.layer], [sel.auroc_macro], marker="o", ms=8, mfc="none", mec="black", mew=1)
    ax.annotate(f"selected: layer {int(sel.layer)}", (sel.layer, sel.auroc_macro), xytext=(8, -3),
                textcoords="offset points", ha="left", va="top", fontsize=7)
    ax.set_xticks(range(n_layers), ["CNN"] + [str(i) for i in range(1, n_layers)], fontsize=7)
    ax.set_xlabel("HuBERT-ECG layer (0 = CNN feature projection)")
    ax.set_ylabel("Dev macro AUROC (fold 8)")
    ax.set_title("Linear probe by layer (best C per layer)", pad=6)
    savefig(fig, "phase3_hubert_layers")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/hubert.yaml")
    ap.add_argument("--with-amplitudes", action="store_true", help="append per-lead log amplitudes")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from the saved grid table")
    args = ap.parse_args()
    if args.plot_only:
        return plot_layers(pd.read_csv(resolve("results/tables/phase3_hubert_layer_grid.csv")))
    cfg = load_config(args.config)
    pc = cfg["probe"]
    NAME = BASE + ("_amp" if args.with_amplitudes else "")
    dcfg = load_config(cfg["data_config"])
    set_seed(cfg["seed"])
    C = dcfg["classes"]
    meta = load_meta(dcfg)
    S = split_frames(meta, dcfg, es_fold=pc["early_stopping_fold"])
    for a, b in [("train", "val"), ("train", "test"), ("val", "test"), ("train_inner", "dev")]:
        assert not set(S[a].patient_id) & set(S[b].patient_id), f"patient overlap {a}/{b}"

    E = np.load(resolve(cfg["embeddings_path"]), mmap_mode="r")        # (N, W, L, D) float16
    assert E.shape[0] == len(meta), "embeddings are not row-aligned with meta.csv"
    n_layers = E.shape[2]
    layers = range(n_layers) if pc["layers"] == "all" else pc["layers"]
    amp = None
    if args.with_amplitudes:
        base_grid = pd.read_csv(resolve(f"results/tables/phase3_{BASE}_layer_grid.csv"))
        layers = [int(base_grid.loc[base_grid.auroc_macro.idxmax(), "layer"])]
        amp = lead_log_amplitudes(open_signals(resolve(cfg["signals_path"])))
        print(f"amplitude variant: layer fixed to {layers[0]} (embedding-only selection), C re-selected")

    def feats(layer, window="mean"):
        e = E[:, :, layer, :].astype(np.float32)
        e = e.mean(1) if window == "mean" else e[:, window]
        return e if amp is None else np.hstack([e, amp])

    def y(df):
        return df[C].values.astype(np.float64)

    def fit_eval(F, fit_df, eval_df, c):
        sc = Standardizer().fit(F[fit_df.row.values])
        p = LinearProbe(C=c, max_iter=pc["max_iter"]).fit(sc.transform(F[fit_df.row.values]), y(fit_df))
        L = p.decision_function(sc.transform(F[eval_df.row.values]))
        return per_class_metrics(y(eval_df), 1 / (1 + np.exp(-L)), C), p, sc

    # 1) select (layer, C) on fold 8
    t0, rows = time.time(), []
    for l in layers:
        F = feats(l)
        for c in pc["C_grid"]:
            m, p, _ = fit_eval(F, S["train_inner"], S["dev"], c)
            rows.append({"layer": l, "C": c, "iters": p.n_iter_, **{k: m[k] for k in [f"auroc_{x}" for x in C] + ["auroc_macro", "auprc_macro"]}})
        best = max((r for r in rows if r["layer"] == l), key=lambda r: r["auroc_macro"])
        print(f"layer {l:2d}: best dev macro AUROC {best['auroc_macro']:.4f} (C={best['C']})", flush=True)
    grid = pd.DataFrame(rows)
    sel = grid.loc[grid.auroc_macro.idxmax()]
    L_best, C_best = int(sel.layer), float(sel.C)
    print(f"selected layer {L_best}, C={C_best}: dev macro AUROC {sel.auroc_macro:.4f}  ({time.time() - t0:.0f}s grid)")

    # window ablation at the selected setting (dev only)
    abl = {w: fit_eval(feats(L_best, w), S["train_inner"], S["dev"], C_best)[0]["auroc_macro"] for w in [0, 1]}
    print(f"window ablation (dev): first 5 s {abl[0]:.4f} | last 5 s {abl[1]:.4f} | mean of both {sel.auroc_macro:.4f}")
    if any(sel.C == g for g in (min(pc["C_grid"]), max(pc["C_grid"]))):
        print("WARNING: selected C is at the edge of the grid")

    # 2) refit on folds 1-8, predict folds 9 and 10
    F = feats(L_best)
    t1 = time.time()
    sc = Standardizer().fit(F[S["train"].row.values])
    probe = LinearProbe(C=C_best, max_iter=pc["max_iter"]).fit(sc.transform(F[S["train"].row.values]), y(S["train"]))
    train_s = time.time() - t1
    results = {}
    for split in ["val", "test"]:
        Lg = probe.decision_function(sc.transform(F[S[split].row.values]))
        save_predictions(NAME, split, S[split], Lg, C)
        results[split] = (y(S[split]), 1 / (1 + np.exp(-Lg)))
    m_val = per_class_metrics(*results["val"], C)
    Yt, Pt = results["test"]
    bs = bootstrap_metrics(Yt, Pt, S["test"].patient_id.values, C,
                           n_boot=cfg["bootstrap"]["n_boot"], seed=cfg["seed"])
    bs.insert(0, "model", NAME)
    tab = resolve("results/tables")
    bs.round(4).to_csv(tab / f"phase3_{NAME}_metrics.csv")
    grid.round(5).to_csv(tab / f"phase3_{NAME}_layer_grid.csv", index=False)

    print("\nTEST (fold 10), patient-level bootstrap 95% CI")
    for c in C + ["macro"]:
        print(f"  {c:6s} AUROC {format_ci(bs, f'auroc_{c}')}   AUPRC {format_ci(bs, f'auprc_{c}')}")
    print(f"  Brier (macro) {format_ci(bs, 'brier_macro')}")
    print(f"VAL (fold 9) macro AUROC {m_val['auroc_macro']:.3f}")

    if not args.with_amplitudes:
        plot_layers(grid)

    log_run(NAME, cfg, {**{f"test_{k}": round(v, 4) for k, v in bs.estimate.items()},
                        **{f"val_{k}": round(v, 4) for k, v in m_val.items()},
                        "layer": L_best, "C": C_best, "dev_auroc_macro": round(float(sel.auroc_macro), 4),
                        "dev_window_ablation": {k: round(v, 4) for k, v in abl.items()},
                        "train_seconds": round(train_s, 1)}, seed=cfg["seed"])


if __name__ == "__main__":
    main()
