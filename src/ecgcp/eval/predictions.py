"""Save/load per-record predictions in one tidy format shared by all models.

Columns: ecg_id, patient_id, strat_fold, sex, age, age_bin, y_<C>, logit_<C>, p_<C>.
Downstream steps (calibration, conformal, corruptions) read only these files.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ecgcp.utils.common import resolve

PRED_DIR = "results/predictions"


def save_predictions(name: str, split: str, frame: pd.DataFrame, logits: np.ndarray,
                     classes: list[str]) -> None:
    out = frame[["patient_id", "strat_fold", "sex", "age", "age_bin"]].copy()
    for k, c in enumerate(classes):
        out[f"y_{c}"] = frame[c].values
        out[f"logit_{c}"] = logits[:, k]
        out[f"p_{c}"] = 1.0 / (1.0 + np.exp(-logits[:, k]))
    d = resolve(PRED_DIR)
    d.mkdir(parents=True, exist_ok=True)
    out.to_csv(d / f"{name}_{split}.csv")


def load_predictions(name: str, split: str, classes: list[str]):
    df = pd.read_csv(resolve(PRED_DIR) / f"{name}_{split}.csv", index_col="ecg_id")
    Y = df[[f"y_{c}" for c in classes]].values
    L = df[[f"logit_{c}" for c in classes]].values
    return df, Y, L
