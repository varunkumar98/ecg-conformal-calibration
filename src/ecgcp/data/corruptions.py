"""Test-time signal corruptions (RQ4). All operate on (N, 12, T) arrays in mV and are deterministic
given the rng, so each corrupted test set is reproducible from (seed, setting).
"""
from __future__ import annotations

import numpy as np

from .labels import LEADS


def gaussian_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Additive white Gaussian noise at a fixed SNR relative to each record-lead's own power
    (variance after removing its mean). A flat lead gets no noise (power 0)."""
    p = x.var(axis=-1, keepdims=True)
    sigma = np.sqrt(p / 10 ** (snr_db / 10))
    return x + rng.standard_normal(x.shape) * sigma


def baseline_wander(x: np.ndarray, amp_mv: float, fs: int, rng: np.random.Generator) -> np.ndarray:
    """Low-frequency baseline drift: a respiration-band sinusoid (0.15-0.3 Hz) plus a slow drift
    (0.05-0.1 Hz), each with amplitude amp_mv / 2 and random phase, shared by all leads of a
    record with lead-specific gains in [0.5, 1] and random sign (the projection differs per lead).
    Peak drift is therefore up to amp_mv."""
    n, L, T = x.shape
    t = np.arange(T) / fs
    w = np.zeros((n, T))
    for lo, hi in [(0.15, 0.30), (0.05, 0.10)]:
        f = rng.uniform(lo, hi, size=(n, 1))
        ph = rng.uniform(0, 2 * np.pi, size=(n, 1))
        w += (amp_mv / 2) * np.sin(2 * np.pi * f * t + ph)
    gain = rng.uniform(0.5, 1.0, size=(n, L, 1)) * rng.choice([-1.0, 1.0], size=(n, L, 1))
    return x + gain * w[:, None, :]


def zero_lead(x: np.ndarray, lead: str) -> np.ndarray:
    """Flat-line one lead (disconnected electrode)."""
    y = x.copy()
    y[:, LEADS.index(lead), :] = 0.0
    return y


def settings(cfg: dict) -> list[dict]:
    """Expand the corruption config into an ordered list of {name, kind, level}."""
    out = [{"name": "clean", "kind": "clean", "level": None}]
    out += [{"name": f"noise_snr{s:g}", "kind": "noise", "level": s} for s in cfg["noise_snr_db"]]
    out += [{"name": f"wander_{a:g}mV", "kind": "wander", "level": a} for a in cfg["wander_mv"]]
    out += [{"name": f"zero_{l}", "kind": "zero_lead", "level": l} for l in cfg["zero_leads"]]
    return out


def apply(x: np.ndarray, setting: dict, fs: int, seed: int, index: int) -> np.ndarray:
    rng = np.random.default_rng([seed, index])
    k, v = setting["kind"], setting["level"]
    if k == "clean":
        return x.copy()
    if k == "noise":
        return gaussian_noise(x, v, rng)
    if k == "wander":
        return baseline_wander(x, v, fs, rng)
    if k == "zero_lead":
        return zero_lead(x, v)
    raise ValueError(k)
