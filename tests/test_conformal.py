import numpy as np

from ecgcp.eval import conformal as cf


def _data(n, seed, shift=0.0):
    rng = np.random.default_rng(seed)
    z = rng.normal(shift, 2, size=(n, 3))
    y = (rng.random((n, 3)) < 1 / (1 + np.exp(-z))).astype(float)
    return z + rng.normal(0, 1, size=z.shape), y          # noisy logits: imperfect model


def test_quantile_finite_sample():
    s = np.arange(1, 10, dtype=float)                       # n=9, alpha=0.1 -> k=ceil(9)=9
    assert cf.conformal_quantile(s, 0.1) == 9
    assert np.isinf(cf.conformal_quantile(s[:5], 0.1))      # k=6 > 5


def test_marginal_and_joint_coverage_hold_on_average():
    cov, joint = [], []
    for t in range(200):
        zc, yc = _data(300, 2 * t)
        zt, yt = _data(300, 2 * t + 1)
        st = cf.set_stats(cf.predict_sets(zt, cf.fit_marginal(zc, yc, 0.1)), yt)
        cov.append(st["covered"].mean(0))
        joint.append(cf.set_stats(cf.predict_sets(zt, cf.fit_joint(zc, yc, 0.1)), yt)["joint_covered"].mean())
    assert (np.mean(cov, 0) >= 0.895).all() and (np.mean(cov, 0) < 0.92).all()
    assert 0.895 <= np.mean(joint) < 0.92


def test_mondrian_restores_group_coverage():
    # group 1 has a shifted label distribution the model does not know about
    def make(n, seed):
        rng = np.random.default_rng(seed)
        g = (rng.random(n) < 0.3).astype(int)
        z = rng.normal(0, 2, size=(n, 1))
        y = (rng.random((n, 1)) < 1 / (1 + np.exp(-(z + 3 * g[:, None])))).astype(float)
        return z, y, g
    covm, covg = [], []
    for t in range(100):
        zc, yc, gc = make(1000, 2 * t)
        zt, yt, gt = make(1000, 2 * t + 1)
        marg = cf.set_stats(cf.predict_sets(zt, cf.fit_marginal(zc, yc, 0.1)), yt)["covered"][gt == 1].mean()
        q = cf.mondrian_q(cf.fit_mondrian(zc, yc, gc, 0.1), gt, 1)
        mond = cf.set_stats(cf.predict_sets(zt, q), yt)["covered"][gt == 1].mean()
        covm.append(marg); covg.append(mond)
    assert np.mean(covm) < 0.87 and np.mean(covg) >= 0.895


def test_sets_invariant_to_temperature():
    zc, yc = _data(500, 0)
    zt, _ = _data(500, 1)
    T = np.array([0.7, 1.3, 2.0])
    a = cf.predict_sets(zt, cf.fit_marginal(zc, yc, 0.1))
    b = cf.predict_sets(zt / T, cf.fit_marginal(zc / T, yc, 0.1))
    assert (a == b).all()


def test_bootstrap_weights_ci():
    pats = np.repeat(np.arange(50), 2)
    W = cf.patient_bootstrap_weights(pats, 200, 0)
    assert W.shape == (200, 100) and np.allclose(W.sum(1), 100)
    x = np.r_[np.ones(50), np.zeros(50)]
    est, lo, hi = cf.weighted_mean_ci(x, W)
    assert est == 0.5 and lo < 0.5 < hi


def test_label_conditional_covers_positives():
    covm, covl = [], []
    for t in range(100):
        rng = np.random.default_rng(t)
        def make(n):
            z = rng.normal(-2.5, 1.5, size=(n, 1))                 # rare positives (~15%)
            y = (rng.random((n, 1)) < 1 / (1 + np.exp(-z))).astype(float)
            return z + rng.normal(0, 1.5, size=z.shape), y
        zc, yc = make(2000); zt, yt = make(2000)
        pos = yt[:, 0] == 1
        covm.append(cf.set_stats(cf.predict_sets(zt, cf.fit_marginal(zc, yc, 0.1)), yt)["covered"][pos].mean())
        q0, q1 = cf.label_conditional_q(cf.fit_label_conditional(zc, yc, 0.1), None, len(zt), 1)
        covl.append(cf.set_stats(cf.predict_sets(zt, q0, q1), yt)["covered"][pos].mean())
    assert np.mean(covm) < 0.85 and np.mean(covl) >= 0.895


def test_weighted_auroc_and_ece_match_reference():
    from sklearn.metrics import roc_auc_score
    from ecgcp.eval.calibration import ece_binary
    rng = np.random.default_rng(0)
    y = (rng.random(300) < 0.3).astype(float)
    s = np.round(rng.normal(y, 1.0), 1)                          # rounding creates ties
    pats = np.repeat(np.arange(150), 2)
    W = cf.patient_bootstrap_weights(pats, 20, 1)
    a = cf.weighted_auroc_boot(y, s, W)
    for b in range(20):
        assert np.isclose(a[b], roc_auc_score(y, s, sample_weight=W[b]))
    p = 1 / (1 + np.exp(-s))
    assert np.isclose(cf.weighted_ece_boot(y, p, np.ones((1, 300)))[0], ece_binary(y, p))
