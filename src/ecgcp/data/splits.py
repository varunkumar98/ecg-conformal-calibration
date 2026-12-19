"""Load metadata and return index arrays for each split (only `use == True` records)."""
from __future__ import annotations

import pandas as pd

from ecgcp.utils.common import resolve


def load_meta(dcfg: dict) -> pd.DataFrame:
    m = pd.read_csv(resolve(dcfg["processed_dir"]) / "meta.csv", index_col="ecg_id")
    m["age_bin"] = pd.Categorical(m["age_bin"], dcfg["age_labels"], ordered=True)
    return m


def split_frames(meta: pd.DataFrame, dcfg: dict, es_fold: int | None = None) -> dict:
    """Return dict of DataFrames: train (folds 1-8), and if es_fold given, train_inner
    (train minus es_fold) and dev (es_fold); plus val (fold 9) and test (fold 10)."""
    m = meta[meta["use"]]
    s = dcfg["splits"]
    out = {"train": m[m.strat_fold.isin(s["train_folds"])],
           "val": m[m.strat_fold.isin(s["val_folds"])],
           "test": m[m.strat_fold.isin(s["test_folds"])]}
    if es_fold is not None:
        assert es_fold in s["train_folds"], "early-stopping fold must be a training fold"
        out["train_inner"] = out["train"][out["train"].strat_fold != es_fold]
        out["dev"] = out["train"][out["train"].strat_fold == es_fold]
    return out
