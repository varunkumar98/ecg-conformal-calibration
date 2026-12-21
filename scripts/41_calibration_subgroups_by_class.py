"""Per-class ECE by subgroup (sex, age bin), raw vs temperature-scaled.

Usage: uv run python scripts/41_calibration_subgroups_by_class.py [--config configs/calibration.yaml]
scripts/40_calibration.py computed per-class subgroup ECE inside its bootstrap but saved only the
macro average. This script repeats that exact computation from the saved test predictions (same
seed, same patient resamples, same 15 equal-width bins, same bias correction) and keeps every class.
It reads only fold-10 predictions; temperatures come from the saved *_ts_test.csv files (fit on fold 9).
Sanity check: the recomputed macro ECE must match phase4_calibration_subgroups.csv.
Output:
  results/tables/phase4_calibration_subgroups_by_class.csv   model, state, group_var, group, class, ECE + 95% CI
"""
import argparse

import numpy as np
import pandas as pd

from ecgcp.eval.calibration import bootstrap_calibration_many, summarize
from ecgcp.eval.predictions import load_predictions
from ecgcp.utils.common import load_config, resolve

sig = lambda z: 1 / (1 + np.exp(-z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/calibration.yaml")
    cfg = load_config(ap.parse_args().config)
    C = load_config(cfg["data_config"])["classes"]
    tab = resolve("results/tables")

    Ps, ref, Y = {}, None, None
    for m in cfg["models"]:
        for st, name in [("raw", m), ("ts", f"{m}_ts")]:
            df, Yt, L = load_predictions(name, cfg["eval_split"], C)
            if ref is None:
                ref, Y = df, Yt
            assert df.index.equals(ref.index) and (Yt == Y).all(), f"{name}: test rows differ"
            assert (df.strat_fold == 10).all(), f"{name}: not the test fold"
            Ps[(m, st)] = sig(L)

    rows = []
    for var in cfg["subgroups"]:
        for g, idx in ref.groupby(var).indices.items():
            gp, gb = bootstrap_calibration_many(Y[idx], {k: P[idx] for k, P in Ps.items()}, ref.patient_id.values[idx],
                                                C, n_boot=cfg["bootstrap"]["n_boot"], seed=cfg["seed"],
                                                n_bins=cfg["ece_bins"])
            for k in Ps:
                keep = [f"ece_{c}" for c in C] + ["ece_macro"]
                s = summarize({x: gp[k][x] for x in keep}, {x: gb[k][x] for x in keep})
                for c in C + ["macro"]:
                    r = s.loc[f"ece_{c}"]
                    rows.append({"model": k[0], "state": k[1], "group_var": var, "group": g, "n": len(idx),
                                 "n_pos": int(Y[idx, C.index(c)].sum()) if c != "macro" else np.nan,
                                 "class": c, "ece": r.estimate, "ci_low": r.ci_low, "ci_high": r.ci_high,
                                 "ece_plugin": r.plugin})
    out = pd.DataFrame(rows)

    # macro rows must reproduce scripts/40 exactly (same resamples), within CSV rounding
    old = pd.read_csv(tab / "phase4_calibration_subgroups.csv")
    old["group"] = old["group"].astype(str)
    mac = out[out["class"] == "macro"].assign(group=lambda d: d.group.astype(str))
    j = mac.merge(old, on=["model", "state", "group_var", "group"])
    assert len(j) == len(old), "subgroup rows do not line up with phase4_calibration_subgroups.csv"
    err = np.abs(j[["ece", "ci_low", "ci_high"]].values - j[["ece_macro", "ece_macro_ci_low", "ece_macro_ci_high"]].values).max()
    assert err < 2e-5, f"macro ECE differs from scripts/40 by {err}"
    print(f"macro ECE matches scripts/40 on {len(j)} rows (max abs diff {err:.1e})")

    out.round(5).to_csv(tab / "phase4_calibration_subgroups_by_class.csv", index=False)
    wide = out[out.state == "ts"].pivot_table(index=["group_var", "group"], columns=["class", "model"], values="ece")
    print(wide.round(3).to_string())


if __name__ == "__main__":
    main()
