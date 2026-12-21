"""Smoke tests: model shapes, dataset standardization, dashboard state assembly."""
import importlib.util
import json

import numpy as np
import torch

from ecgcp.data.dataset import ECGMemmap
from ecgcp.models.xresnet1d import XResNet1d, n_params
from ecgcp.utils.common import REPO_ROOT


def test_xresnet1d_shapes_and_identity_init():
    m = XResNet1d(12, 5).eval()
    x = torch.randn(3, 12, 1000)
    assert m(x).shape == (3, 5)
    assert m.features(x).shape == (3, 512)
    assert 1e6 < n_params(m) < 5e6
    # zero-init BN in residual branches: each block starts as (ReLU of) its shortcut
    blk = m.body[0]
    assert torch.all(blk.convs[1][1].weight == 0)


def test_dataset_standardizes_with_given_stats():
    X = np.random.default_rng(0).normal(2.0, 3.0, size=(4, 12, 50)).astype(np.float16)
    ds = ECGMemmap(X, np.arange(4), np.zeros((4, 5)), np.full(12, 2.0), np.full(12, 3.0))
    x, y = ds[1]
    assert x.dtype == torch.float32 and x.shape == (12, 50) and y.shape == (5,)
    np.testing.assert_allclose(x.numpy(), (X[1].astype(np.float32) - 2) / 3, atol=1e-6)


def test_dashboard_state_is_json_serialisable():
    spec = importlib.util.spec_from_file_location("srv", REPO_ROOT / "app/dashboard/server.py")
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)
    s = srv.state()
    json.dumps(s, default=float)
    assert {"runs", "run", "leaderboard", "classes"} <= set(s)
    assert isinstance(srv.signature(), tuple)


def test_dashboard_results_payload_matches_tables():
    """Analysis payload is strict JSON (no NaN, which browsers reject) and mirrors the result tables."""
    import pandas as pd
    spec = importlib.util.spec_from_file_location("res", REPO_ROOT / "app/dashboard/results.py")
    res = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(res)
    d = res.build()
    json.dumps(d, allow_nan=False)
    assert {"accuracy", "calibration", "reliability", "conformal", "robustness", "explain"} <= set(d)
    t = pd.read_csv(REPO_ROOT / "results/tables/phase1_lgbm_metrics.csv", index_col="metric")
    assert d["accuracy"]["lgbm"]["auroc_macro"][0] == round(float(t.loc["auroc_macro", "estimate"]), 4)
    for m, states in d["reliability"].items():
        for pts in states["raw"].values():
            assert all(0 <= p[0] <= 1 and 0 <= p[1] <= 1 for p in pts)
    # per-class subgroup ECE: every model x state x class has all six subgroups, CI brackets the estimate,
    # and the dataset facts agree with the test-fold size used everywhere else
    gbc = d["calibration"]["groups_by_class"]
    for m in res.MODELS:
        for st in ("raw", "ts"):
            for c in res.CLASSES:
                g = gbc[m][st][c]
                assert set(g) == {"sex:0", "sex:1", "age_bin:<40", "age_bin:40-59", "age_bin:60-74", "age_bin:>=75"}
                assert all(lo <= est <= hi for est, lo, hi in g.values())
    assert d["dataset"]["records"]["test"] == 2158 and d["dataset"]["patients"]["test"] == 1877
