"""Paired test-set comparison of all trained models (patient-level paired bootstrap).

Usage: uv run python scripts/32_compare_models.py
Output: results/tables/compare_test_auroc_deltas.csv (one row per model pair x metric)
"""
from itertools import combinations

import numpy as np
import pandas as pd

from ecgcp.eval.metrics import paired_bootstrap_delta
from ecgcp.eval.predictions import load_predictions
from ecgcp.utils.common import load_config, resolve

MODELS = ["lgbm", "resnet1d", "hubert", "hubert_amp"]


def main():
    dcfg = load_config("configs/data.yaml")
    C = dcfg["classes"]
    preds = {m: load_predictions(m, "test", C) for m in MODELS}
    ref = preds[MODELS[0]][0]
    for m, (df, Y, _) in preds.items():
        assert df.index.equals(ref.index), f"{m}: test rows differ"
        assert (Y == preds[MODELS[0]][1]).all(), f"{m}: labels differ"
    y, groups = preds[MODELS[0]][1], ref.patient_id.values
    out = []
    for a, b in combinations(MODELS, 2):
        pa, pb = (1 / (1 + np.exp(-preds[m][2])) for m in (a, b))
        d = paired_bootstrap_delta(y, pa, pb, groups, C, n_boot=1000, seed=dcfg["seed"])
        d.insert(0, "model_a", a); d.insert(1, "model_b", b)
        out.append(d)
        r = d.loc["delta_auroc_macro"]
        print(f"{a:9s} - {b:9s}: macro dAUROC {r.estimate:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]  p={r.p_two_sided:.3f}")
        for c in C:
            r = d.loc[f"delta_auroc_{c}"]
            print(f"    {c:5s} {r.estimate:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]  p={r.p_two_sided:.3f}")
    pd.concat(out).round(4).to_csv(resolve("results/tables/compare_test_auroc_deltas.csv"))


if __name__ == "__main__":
    main()
