"""Label-permutation leakage check for the feature model.

Run as a separate process (python -m ecgcp.eval.leakage): LightGBM and PyTorch each ship
an OpenMP runtime and segfault when loaded into the same process on macOS.
Prints a JSON list of test AUROCs obtained with shuffled training labels.
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from ecgcp.data.splits import load_meta, split_frames
from ecgcp.utils.common import load_config, resolve


def permutation_aurocs(seed: int = 0, rounds: int = 200) -> list[float]:
    import lightgbm as lgb

    dcfg = load_config("configs/data.yaml")
    F = np.load(resolve("data/processed/features_nk.npy"))
    S = split_frames(load_meta(dcfg), dcfg)
    rng = np.random.default_rng(seed)
    tr, te = S["train"], S["test"]
    out = []
    for c in dcfg["classes"]:
        y = rng.permutation(tr[c].values)        # break signal-label link, keep prevalence
        b = lgb.train({"objective": "binary", "verbose": -1, "num_threads": 4, "seed": seed,
                       "learning_rate": 0.05}, lgb.Dataset(F[tr.row.values], y), rounds)
        out.append(float(roc_auc_score(te[c].values, b.predict(F[te.row.values]))))
    return out


if __name__ == "__main__":
    print(json.dumps(permutation_aurocs()))
