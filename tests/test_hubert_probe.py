import numpy as np
import pytest

from ecgcp.models.linear_probe import LinearProbe, Standardizer


def test_probe_matches_sklearn():
    from sklearn.linear_model import LogisticRegression
    rng = np.random.default_rng(0)
    X = rng.standard_normal((600, 20))
    w = rng.standard_normal((20, 3))
    Y = (X @ w + rng.standard_normal((600, 3)) > 0).astype(float)
    X = Standardizer().fit(X).transform(X).astype(np.float64)   # sklearn solves float32 input in float32
    for C in (0.01, 1.0):
        p = LinearProbe(C=C).fit(X, Y)
        for k in range(3):
            sk = LogisticRegression(C=C, tol=1e-12, max_iter=100000).fit(X, Y[:, k])
            np.testing.assert_allclose(p.coef_[k], sk.coef_[0], atol=1e-5)
            np.testing.assert_allclose(p.intercept_[k], sk.intercept_[0], atol=1e-5)


def test_preprocess_shapes_and_range():
    from ecgcp.models import hubert_ecg as H
    rng = np.random.default_rng(0)
    rec = rng.standard_normal((12, 1000)).cumsum(-1) * 0.01      # 10 s at 100 Hz
    x = H.preprocess(rec, fs=100)
    assert x.shape == (2, 6000) and x.dtype == np.float32
    assert np.isfinite(x).all() and np.abs(x).max() < 1.5        # [-1, 1] up to decimation ringing
    with pytest.raises(AssertionError):
        H.preprocess(rec[:, :800], fs=100)                         # second window would be short


def test_bandpass_odd_taps_like_biosppy():
    from scipy import signal
    from ecgcp.models.hubert_ecg import bandpass
    x = np.random.default_rng(1).standard_normal(1000)
    b = signal.firwin(31, [0.05 / 50, 47 / 50], pass_zero=False)    # int(0.3*100)=30 -> 31 taps
    np.testing.assert_allclose(bandpass(x, 100), signal.filtfilt(b, [1.0], x))


def test_lead_log_amplitudes():
    from ecgcp.features.amplitude import lead_log_amplitudes
    X = np.zeros((3, 12, 100), np.float16)
    X[1, 0, 10], X[1, 0, 20] = 1.0, -0.5            # lead I peak-to-peak 1.5 mV
    a = lead_log_amplitudes(X, batch=2)
    assert a.shape == (3, 12)
    np.testing.assert_allclose(a[1, 0], np.log(1.5 + 1e-3), rtol=1e-6)
    np.testing.assert_allclose(a[0], np.log(1e-3), rtol=1e-6)
