"""Handcrafted ECG features (neurokit2 + numpy) for the classical baseline.

`extract_features(sig, fs)` is a pure function of one (12, T) record, so the same code
runs on clean data (Phase 1) and on corrupted test signals (Phase 6).

Feature groups
--------------
Rhythm / HRV (from R-peaks on a reference lead):
    n_beats, hr_mean, hr_std, rr_mean_ms, rr_std_ms, sdnn, rmssd, pnn50
Intervals (median over beats, neurokit2 DWT delineation on the reference lead):
    pr_ms  = P onset -> Q peak       qrs_ms = Q peak -> S peak
    qt_ms  = Q peak  -> T offset     qtc_bazett_ms = qt_ms / sqrt(RR[s])
    p_dur_ms, t_dur_ms = wave onset -> offset
    neurokit2's R_Onsets/R_Offsets were implausible on PTB-XL 100 Hz (median "QRS" 170 ms
    and "PR" 80 ms on normal ECGs), so intervals are anchored on Q/S peaks instead.
    Validated on train records (scripts/10_validate_intervals.py): medians on NORM
    QRS 100 / PR 150 / QT 380 ms; longer QRS in CLBBB/CRBBB and longer PR in 1AVB.
    These are proxies quantized to 10 ms and they underestimate extreme values.
Per lead (12 leads) whole-signal statistics:
    mean, std, skew, kurt, min, max, ptp, p05, p95
Per lead median-beat morphology (beats aligned on reference-lead R-peaks):
    r_amp (max in R +-50 ms), s_amp (min in R..R+80 ms), q_amp (min in R-80..R ms),
    st_amp (mean R+80..R+120 ms), t_amp (signed extreme R+150..R+400 ms),
    qrs_area (sum |x| R-50..R+80 ms, mV*s)
Meta: ref_lead (index of the lead used for R-peak detection), ok (1 if detection worked)

Missing values are NaN (LightGBM handles them natively).
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

from ecgcp.data.labels import LEADS

REF_LEAD_ORDER = [1, 10, 0, 7]   # II, V5, I, V2: fallback chain for R-peak detection
STAT_NAMES = ["mean", "std", "skew", "kurt", "min", "max", "ptp", "p05", "p95"]
MORPH_NAMES = ["r_amp", "s_amp", "q_amp", "st_amp", "t_amp", "qrs_area"]
RHYTHM_NAMES = ["n_beats", "hr_mean", "hr_std", "rr_mean_ms", "rr_std_ms",
                "sdnn", "rmssd", "pnn50"]
INTERVAL_NAMES = ["pr_ms", "qrs_ms", "qt_ms", "qtc_bazett_ms", "p_dur_ms", "t_dur_ms"]


def feature_names() -> list[str]:
    names = list(RHYTHM_NAMES) + list(INTERVAL_NAMES)
    names += [f"{l}_{s}" for l in LEADS for s in STAT_NAMES]
    names += [f"{l}_{m}" for l in LEADS for m in MORPH_NAMES]
    return names + ["ref_lead", "ok"]


def _rpeaks(sig: np.ndarray, fs: int):
    """Detect R-peaks on the first lead of the fallback chain giving a plausible rhythm."""
    import neurokit2 as nk

    for li in REF_LEAD_ORDER:
        x = sig[li]
        if np.std(x) < 1e-3:          # flat / missing lead
            continue
        try:
            clean = nk.ecg_clean(x, sampling_rate=fs)
            _, info = nk.ecg_peaks(clean, sampling_rate=fs)
            r = np.asarray(info["ECG_R_Peaks"], dtype=int)
        except Exception:
            continue
        if len(r) >= 3:
            hr = 60 * fs / np.median(np.diff(r))
            if 25 <= hr <= 250:
                return li, clean, r
    return None, None, None


def _median_ms(onsets, offsets, fs):
    a, b = np.asarray(onsets, float), np.asarray(offsets, float)
    n = min(len(a), len(b))
    d = (b[:n] - a[:n]) * 1000.0 / fs
    d = d[np.isfinite(d) & (d > 0)]
    return float(np.median(d)) if len(d) else np.nan


def _intervals(clean, r, fs):
    import neurokit2 as nk

    out = dict.fromkeys(INTERVAL_NAMES, np.nan)
    try:
        _, w = nk.ecg_delineate(clean, r, sampling_rate=fs, method="dwt")
    except Exception:
        return out
    out["pr_ms"] = _median_ms(w["ECG_P_Onsets"], w["ECG_Q_Peaks"], fs)
    out["qrs_ms"] = _median_ms(w["ECG_Q_Peaks"], w["ECG_S_Peaks"], fs)
    out["qt_ms"] = _median_ms(w["ECG_Q_Peaks"], w["ECG_T_Offsets"], fs)
    out["p_dur_ms"] = _median_ms(w["ECG_P_Onsets"], w["ECG_P_Offsets"], fs)
    out["t_dur_ms"] = _median_ms(w["ECG_T_Onsets"], w["ECG_T_Offsets"], fs)
    rr_s = np.median(np.diff(r)) / fs
    if np.isfinite(out["qt_ms"]) and rr_s > 0:
        out["qtc_bazett_ms"] = out["qt_ms"] / np.sqrt(rr_s)
    return out


def _rhythm(r, fs):
    rr = np.diff(r) * 1000.0 / fs
    drr = np.diff(rr)
    hr = 60000.0 / rr
    return {"n_beats": float(len(r)), "hr_mean": hr.mean(), "hr_std": hr.std(),
            "rr_mean_ms": rr.mean(), "rr_std_ms": rr.std(), "sdnn": rr.std(ddof=1),
            "rmssd": np.sqrt(np.mean(drr ** 2)) if len(drr) else np.nan,
            "pnn50": 100.0 * np.mean(np.abs(drr) > 50) if len(drr) else np.nan}


def _median_beat(sig, r, fs, pre_s=0.25, post_s=0.45):
    pre, post = int(round(pre_s * fs)), int(round(post_s * fs))
    r = r[(r - pre >= 0) & (r + post <= sig.shape[1])]
    if len(r) < 2:
        return None, pre
    beats = np.stack([sig[:, k - pre:k + post] for k in r])      # (B, 12, L)
    return np.median(beats, axis=0), pre


def _morphology(beat, pre, fs):
    def win(a, b):
        return slice(pre + int(round(a * fs)), pre + int(round(b * fs)) + 1)

    out = {}
    for li, lead in enumerate(LEADS):
        x = beat[li] - np.median(beat[li, :max(1, pre - int(0.1 * fs))])  # PR-ish baseline
        t_seg = x[win(0.15, 0.40)]
        out[f"{lead}_r_amp"] = x[win(-0.05, 0.05)].max()
        out[f"{lead}_s_amp"] = x[win(0.0, 0.08)].min()
        out[f"{lead}_q_amp"] = x[win(-0.08, 0.0)].min()
        out[f"{lead}_st_amp"] = x[win(0.08, 0.12)].mean()
        out[f"{lead}_t_amp"] = t_seg[np.argmax(np.abs(t_seg))]
        out[f"{lead}_qrs_area"] = np.abs(x[win(-0.05, 0.08)]).sum() / fs
    return out


def extract_features(sig: np.ndarray, fs: int = 100) -> np.ndarray:
    """Return a 1D float32 feature vector (order = feature_names()) for one (12, T) record."""
    sig = np.asarray(sig, dtype=np.float64)
    f = dict.fromkeys(feature_names(), np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        for li, lead in enumerate(LEADS):
            x = sig[li]
            p05, p95 = np.percentile(x, [5, 95])
            f.update({f"{lead}_mean": x.mean(), f"{lead}_std": x.std(),
                      f"{lead}_skew": stats.skew(x), f"{lead}_kurt": stats.kurtosis(x),
                      f"{lead}_min": x.min(), f"{lead}_max": x.max(),
                      f"{lead}_ptp": np.ptp(x), f"{lead}_p05": p05, f"{lead}_p95": p95})
        ref, clean, r = _rpeaks(sig, fs)
        f["ok"] = float(ref is not None)
        if ref is not None:
            f["ref_lead"] = float(ref)
            f.update(_rhythm(r, fs))
            f.update(_intervals(clean, r, fs))
            beat, pre = _median_beat(sig, r, fs)
            if beat is not None:
                f.update(_morphology(beat, pre, fs))
    return np.array([f[k] for k in feature_names()], dtype=np.float32)


def _worker(args):
    X_path, rows, fs = args
    X = np.load(X_path, mmap_mode="r")
    return np.stack([extract_features(X[i].astype(np.float64), fs) for i in rows])


def extract_all(X_path, rows: np.ndarray, fs: int = 100, n_jobs: int = 4,
                chunk: int = 256) -> np.ndarray:
    """Parallel feature extraction over memmap rows. Each worker opens the memmap itself."""
    from concurrent.futures import ProcessPoolExecutor

    from tqdm import tqdm

    chunks = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    jobs = [(str(X_path), c, fs) for c in chunks]
    if n_jobs <= 1:
        parts = [_worker(j) for j in tqdm(jobs, desc="features")]
    else:
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            parts = list(tqdm(ex.map(_worker, jobs), total=len(jobs), desc="features",
                              mininterval=10))
    return np.concatenate(parts)
