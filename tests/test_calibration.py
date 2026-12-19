import numpy as np
from sklearn.metrics import roc_auc_score

from ecgcp.eval.calibration import TemperatureScaler, ece_binary


def _sim(n=20000, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2, size=(n, 3))
    y = (rng.random((n, 3)) < 1 / (1 + np.exp(-z))).astype(float)
    return z * scale, y          # scale > 1 -> over-confident logits


def test_ece_small_when_calibrated_large_when_not():
    z, y = _sim()
    p = 1 / (1 + np.exp(-z))
    assert ece_binary(y[:, 0], p[:, 0]) < 0.015
    assert ece_binary(y[:, 0], p[:, 0], adaptive=True) < 0.015
    p_bad = 1 / (1 + np.exp(-3 * z))
    assert ece_binary(y[:, 0], p_bad[:, 0]) > 0.05


def test_ece_hand_example():
    # bin [0.8,0.867): p=0.8 x2, y=(1,0) -> |0.5-0.8| = 0.3 weighted 2/4; bin of p=0.1 x2, y=0 -> 0.1 weighted 2/4
    assert np.isclose(ece_binary(np.array([1, 0, 0, 0]), np.array([0.8, 0.8, 0.1, 0.1])), 0.2)


def test_temperature_recovers_scale_and_keeps_auroc():
    z, y = _sim(scale=2.5)
    ts = TemperatureScaler().fit(z, y)
    np.testing.assert_allclose(ts.T_, 2.5, rtol=0.08)
    zt = ts.transform(z)
    for k in range(3):
        assert np.isclose(roc_auc_score(y[:, k], z[:, k]), roc_auc_score(y[:, k], zt[:, k]))
    assert not ts.at_bound_.any()


def test_bias_corrected_ece_inside_ci_and_p_consistent():
    from ecgcp.eval.calibration import bootstrap_calibration_many, paired_delta, summarize
    z, y = _sim(n=2000, seed=3)
    groups = np.repeat(np.arange(1000), 2)
    Ps = {"cal": 1 / (1 + np.exp(-z)), "over": 1 / (1 + np.exp(-2 * z))}
    point, boots = bootstrap_calibration_many(y, Ps, groups, ["a", "b", "c"], n_boot=300, seed=0)
    s = summarize(point["cal"], boots["cal"])
    assert (s.ci_low <= s.estimate).all() and (s.estimate <= s.ci_high).all()
    assert s.loc["ece_macro", "bootstrap_bias"] > 0                 # ECE inflates under resampling
    d = paired_delta(point["over"], boots["over"], point["cal"], boots["cal"], ["ece_macro", "nll_macro"])
    for r in d.itertuples():
        assert (r.ci_low > 0 or r.ci_high < 0) == (r.p_two_sided < 0.05)
    assert d.loc["ece_macro", "delta"] > 0
