import numpy as np

from ecgcp.data import corruptions as cr
from ecgcp.quality import sqi


def _ecg(n=20, T=1000, fs=100, seed=0):
    """Synthetic beat train: narrow Gaussian 'QRS' spikes at ~70 bpm plus a small T wave."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / fs
    x = np.zeros((n, 12, T))
    for i in range(n):
        for r in np.arange(0.3, 10, 60 / rng.uniform(60, 80)):
            x[i] += np.exp(-((t - r) / 0.012) ** 2) + 0.2 * np.exp(-((t - r - 0.3) / 0.06) ** 2)
    return x * rng.uniform(0.5, 1.5, (n, 12, 1))


def test_descriptors_respond_to_each_corruption():
    x = _ecg(); rng = np.random.default_rng(1)
    base = sqi.lead_descriptors(x)
    noisy = sqi.lead_descriptors(cr.gaussian_noise(x, 5, rng))
    wand = sqi.lead_descriptors(cr.baseline_wander(x, 1.0, 100, rng))
    flat = sqi.lead_descriptors(cr.zero_lead(x, "V1"))
    assert noisy[..., 0].mean() > 3 * base[..., 0].mean()            # hf up with noise
    assert noisy[..., 2].mean() < base[..., 2].mean()                # kurtosis down with noise
    assert wand[..., 1].mean() > 3 * base[..., 1].mean()             # lf up with wander
    assert flat[:, 6, 4].all() and not flat[:, :6, 4].any()          # exactly V1 flagged flat


def test_record_features_ignore_flat_leads():
    d = sqi.lead_descriptors(cr.zero_lead(_ecg(), "II"))
    F, names = sqi.record_features(d)
    assert np.isfinite(F).all() and (F[:, names.index("n_flat")] == 1).all()
    F0, _ = sqi.record_features(sqi.lead_descriptors(_ecg()))
    assert np.allclose(F[:, names.index("ptp_min")], F0[:, names.index("ptp_min")], atol=1.0)


def test_quality_aware_conformal_restores_coverage_in_noisy_bin():
    """Synthetic: logits get noisier as quality worsens. A single threshold under-covers the
    noisy bin; quality-binned label-conditional thresholds restore ~1 - alpha in every bin."""
    from ecgcp.eval import conformal as cf
    from ecgcp.quality.trust import QualityAwareConformal
    rng = np.random.default_rng(0)

    def draw(n):
        q = rng.uniform(0, 1, n)
        y = (rng.random((n, 2)) < 0.3).astype(int)
        L = (2 * y - 1) * 2.0 + rng.normal(0, 0.5 + 3 * q[:, None], (n, 2))
        return L, y, q

    Lc, Yc, qc = draw(20000)
    Lt, Yt, qt = draw(20000)
    flat = np.zeros(len(Lt)); flat[:5] = 1
    qa = QualityAwareConformal(0.1, 4).fit(Lc, Yc, qc)
    sets, ab = qa.predict(Lt, qt, flat)
    assert ab.sum() == 5
    cov = cf.set_stats(sets, Yt)["covered"]
    noisy = qt > 0.75
    pos = Yt == 1
    assert abs(cov[noisy & pos[:, 0], 0].mean() - 0.9) < 0.03       # positives in the noisy bin
    plain = QualityAwareConformal(0.1, None).fit(Lc, Yc, qc)
    cov0 = cf.set_stats(plain.predict(Lt, qt)[0], Yt)["covered"]
    assert cov0[noisy & pos[:, 0], 0].mean() < 0.85                  # one threshold under-covers there
