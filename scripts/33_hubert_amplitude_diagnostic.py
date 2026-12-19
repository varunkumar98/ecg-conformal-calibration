"""Phase 3c (diagnostic, fold 8 only): does per-lead min-max scaling cost HYP?

HuBERT-ECG's preprocessing scales each lead to [-1, 1], discarding absolute voltage,
on which hypertrophy criteria (e.g. Sokolow-Lyon) rely. We append the 12 per-lead
log peak-to-peak amplitudes (raw mV) to the selected-layer embedding and compare on
the dev fold. Probe fit on folds 1-7; folds 9/10 untouched.

Usage: uv run python scripts/33_hubert_amplitude_diagnostic.py
Output: results/tables/phase3_hubert_amplitude_diagnostic.csv
"""
import json

import numpy as np
import pandas as pd

from ecgcp.data.memmap import open_signals
from ecgcp.data.splits import load_meta, split_frames
from ecgcp.eval.metrics import per_class_metrics
from ecgcp.features.amplitude import lead_log_amplitudes
from ecgcp.models.linear_probe import LinearProbe, Standardizer
from ecgcp.utils.common import load_config, resolve


def main():
    cfg = load_config("configs/hubert.yaml")
    d = load_config(cfg["data_config"])
    C = d["classes"]
    run = json.load(open(sorted(resolve("results/runs").glob("*_hubert.json"))[-1]))
    layer, c_emb = run["layer"], run["C"]
    S = split_frames(load_meta(d), d, es_fold=cfg["probe"]["early_stopping_fold"])
    tr, dv = S["train_inner"], S["dev"]

    X = open_signals(resolve(cfg["signals_path"]))
    amp = lead_log_amplitudes(X)
    E = np.load(resolve(cfg["embeddings_path"]), mmap_mode="r")[:, :, layer, :].astype(np.float32).mean(1)

    def score(F, c):
        sc = Standardizer().fit(F[tr.row.values])
        p = LinearProbe(C=c).fit(sc.transform(F[tr.row.values]), tr[C].values)
        L = p.decision_function(sc.transform(F[dv.row.values]))
        return per_class_metrics(dv[C].values, 1 / (1 + np.exp(-L)), C)

    rows = []
    for name, F, c in [(f"embedding (layer {layer})", E, c_emb),
                       ("embedding + 12 log amplitudes", np.hstack([E, amp]), c_emb),
                       ("12 log amplitudes only", amp, 1.0)]:
        m = score(F, c)
        rows.append({"features": name, **{f"dev_auroc_{k}": m[f"auroc_{k}"] for k in C + ["macro"]}})
        print(f"{name:32s} macro {m['auroc_macro']:.4f} | " + " ".join(f"{k} {m['auroc_' + k]:.3f}" for k in C))
    pd.DataFrame(rows).round(4).to_csv(resolve("results/tables/phase3_hubert_amplitude_diagnostic.csv"), index=False)


if __name__ == "__main__":
    main()
