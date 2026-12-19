"""Leakage guard: with shuffled training labels the classical model must be at chance."""
import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ecgcp.data.splits import split_frames
from ecgcp.utils.common import load_config, resolve

DCFG = load_config("configs/data.yaml")
FEAT = resolve("data/processed/features_nk.npy")


@pytest.mark.skipif(not FEAT.exists(), reason="run scripts/11_extract_features.py first")
def test_shuffled_labels_give_chance_auroc(meta):
    lgb = pytest.importorskip("lightgbm")
    F = np.load(FEAT)
    S = split_frames(meta, DCFG)
    rng = np.random.default_rng(0)
    tr, te = S["train"], S["test"]
    aucs = []
    for c in DCFG["classes"]:
        y = rng.permutation(tr[c].values)          # break signal-label link, keep prevalence
        b = lgb.train({"objective": "binary", "verbose": -1, "num_threads": 4, "seed": 0,
                       "learning_rate": 0.05}, lgb.Dataset(F[tr.row.values], y),
                      num_boost_round=200)
        aucs.append(roc_auc_score(te[c].values, b.predict(F[te.row.values])))
    # Leakage can only push AUROC *above* chance, so the check is one-sided.
    # Two-sided deviations (e.g. 0.43) occur because a model fit to shuffled labels still
    # ranks by structured features that correlate with the true labels in either direction.
    assert max(aucs) < 0.56, aucs
    assert abs(np.mean(aucs) - 0.5) < 0.05, aucs


def test_no_patient_overlap_in_lgbm_protocol(meta):
    S = split_frames(meta, DCFG, es_fold=8)
    assert not set(S["dev"].patient_id) & set(S["train_inner"].patient_id)
    for a in ["train", "dev", "train_inner"]:
        for b in ["val", "test"]:
            assert not set(S[a].patient_id) & set(S[b].patient_id)
