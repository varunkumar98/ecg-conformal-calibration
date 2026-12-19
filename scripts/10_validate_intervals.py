"""Sanity-check neurokit2 interval proxies on known phenotypes (train folds only).

Usage: uv run python scripts/10_validate_intervals.py
Expected: NORM QRS ~80-110, PR ~120-200, QT ~350-440 ms; CLBBB/CRBBB longer QRS;
1AVB longer PR. Writes results/tables/interval_validation.csv.
"""
import warnings, numpy as np, pandas as pd, neurokit2 as nk
warnings.filterwarnings("ignore")
X = np.load("data/processed/X100_f16.npy", mmap_mode="r")
m = pd.read_csv("data/processed/meta.csv", index_col=0)
def med(a, b, fs=100):
    a, b = np.asarray(a, float), np.asarray(b, float); n = min(len(a), len(b))
    d = (b[:n] - a[:n]) * 1000 / fs; d = d[np.isfinite(d) & (d > 0)]
    return np.median(d) if len(d) else np.nan
def run(sub):
    rows = []
    for r in sub.row:
        try:
          c = nk.ecg_clean(X[r, 1].astype(float), sampling_rate=100); _, info = nk.ecg_peaks(c, sampling_rate=100)
          _, w = nk.ecg_delineate(c, info["ECG_R_Peaks"], sampling_rate=100, method="dwt")
        except Exception:
          continue
        rows.append([med(w["ECG_Q_Peaks"], w["ECG_S_Peaks"]), med(w["ECG_P_Onsets"], w["ECG_Q_Peaks"]),
                     med(w["ECG_Q_Peaks"], w["ECG_T_Offsets"])])
    return np.nanmedian(np.array(rows), 0).round(0)
tr = m[m.split == "train"]
out = {}
out["NORM only"] = run(tr[(tr.NORM == 1) & (tr.n_labels == 1)].sample(150, random_state=0))
# complete bundle branch blocks (CLBBB / CRBBB) should have QRS >= 120 ms
bbb = tr[tr.scp_codes.str.contains("CLBBB|CRBBB")]
out["CLBBB/CRBBB"] = run(bbb.sample(min(150, len(bbb)), random_state=0))
# first-degree AV block should have PR > 200 ms
avb = tr[tr.scp_codes.str.contains("1AVB")]
out["1AVB"] = run(avb.sample(min(150, len(avb)), random_state=0))
df = pd.DataFrame(out, index=["qrs_ms (Q-S)", "pr_ms (Pon-Q)", "qt_ms (Q-Toff)"]).T
df.to_csv("results/tables/interval_validation.csv")
print(df)
