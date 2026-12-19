"""Leakage guard: with shuffled training labels the classical model must be at chance."""
import json
import subprocess
import sys

import numpy as np
import pytest

from ecgcp.data.splits import split_frames
from ecgcp.utils.common import REPO_ROOT, load_config, resolve

DCFG = load_config("configs/data.yaml")
FEAT = resolve("data/processed/features_nk.npy")


@pytest.mark.skipif(not FEAT.exists(), reason="run scripts/11_extract_features.py first")
def test_shuffled_labels_give_chance_auroc():
    # Subprocess: LightGBM and torch OpenMP runtimes segfault in one process on macOS.
    out = subprocess.run([sys.executable, "-m", "ecgcp.eval.leakage"], capture_output=True,
                         text=True, cwd=REPO_ROOT, check=True)
    aucs = json.loads(out.stdout.strip().splitlines()[-1])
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
