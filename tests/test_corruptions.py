import numpy as np

from ecgcp.data import corruptions as cr


def test_noise_hits_target_snr():
    rng = np.random.default_rng(0)
    t = np.arange(1000) / 100
    x = np.broadcast_to(np.sin(2 * np.pi * 1.2 * t), (50, 12, 1000)).copy()
    for snr in (20, 5, 0):
        y = cr.gaussian_noise(x, snr, rng)
        measured = 10 * np.log10(x.var(-1).mean() / (y - x).var(-1).mean())
        assert abs(measured - snr) < 0.2


def test_wander_amplitude_and_band():
    x = np.zeros((200, 12, 1000))
    y = cr.baseline_wander(x, 1.0, 100, np.random.default_rng(1))
    assert np.abs(y).max() <= 1.0 + 1e-9 and np.abs(y).max() > 0.6
    spec = np.abs(np.fft.rfft(y, axis=-1)) ** 2
    f = np.fft.rfftfreq(1000, 1 / 100)
    assert spec[..., f > 1.0].sum() / spec.sum() < 0.02          # energy stays below 1 Hz


def test_zero_lead_and_determinism():
    x = np.random.default_rng(2).standard_normal((5, 12, 100))
    y = cr.zero_lead(x, "V1")
    assert (y[:, 6] == 0).all() and np.array_equal(np.delete(y, 6, 1), np.delete(x, 6, 1))
    s = {"name": "noise_snr10", "kind": "noise", "level": 10}
    assert np.array_equal(cr.apply(x, s, 100, 42, 3), cr.apply(x, s, 100, 42, 3))
    assert not np.array_equal(cr.apply(x, s, 100, 42, 3), cr.apply(x, s, 100, 42, 4))
