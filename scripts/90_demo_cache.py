"""Phase 8: cache everything the demo shows, so the demo runs no model.

For every test ECG, model and recording condition (clean + 18 corruptions) this stores the saved
logits, temperature-scaled probabilities, and the per-class answer of two conformal predictors:
  standard     label-conditional conformal fit on fold 9 (Phase 5 / 7b "baseline")
  trust layer  quality-binned label-conditional conformal on fold 9 + noisy copies, plus the
               flat-lead guard (Phase 7b "qa+guard")
Both are refit exactly as scripts/83_trust_eval.py does; the script asserts that the cached
answers reproduce trust_eval.csv, so the demo cannot drift from the reported numbers.

Answer codes: 0 absent, 1 present, 2 unsure (both kept), 3 empty set.
Output: data/processed/demo/cache.npz  (~5 MB)
"""
from __future__ import annotations

import pickle

import numpy as np
import pandas as pd

from ecgcp.data import corruptions as cr
from ecgcp.data.splits import load_meta
from ecgcp.eval import conformal as cf
from ecgcp.eval.predictions import load_predictions
from ecgcp.quality import sqi
from ecgcp.quality.trust import QualityAwareConformal
from ecgcp.utils.common import load_config, resolve


def answer_codes(sets: np.ndarray) -> np.ndarray:
    a0, a1 = sets[..., 0], sets[..., 1]
    return np.select([a0 & a1, a1, a0], [2, 1, 0], 3).astype(np.int8)


def main():
    cfg = load_config("configs/trust.yaml")
    dcfg = load_config(cfg["data_config"])
    ccfg = load_config("configs/corruptions.yaml")
    C, alpha = dcfg["classes"], cfg["alpha"]
    meta = load_meta(dcfg)
    qdir = resolve(cfg["out_dir"])
    qm = pickle.load(open(qdir / "quality_model.pkl", "rb"))
    copies = ["clean"] + [f"aug{c}" for c in range(cfg["augment"]["copies"])]
    q_cal = {}
    for c in copies:
        D, _, _ = sqi.compute(np.load(qdir / "cal" / f"{c}.npy", mmap_mode="r"), fs=cfg["fs"])
        q_cal[c] = qm.score(sqi.model_inputs(D))
    qt = dict(np.load(qdir / "sqi_corrupt.npz"))
    test_rows = np.load(resolve(ccfg["out_dir"]) / "rows.npy")
    settings = [s["name"] for s in cr.settings(ccfg)]
    temps = pd.read_csv(resolve("results/tables/phase4_temperatures.csv"), index_col="model")
    qp = np.concatenate([q_cal[c] for c in copies])

    out = {"settings": np.array(settings), "classes": np.array(C), "models": np.array(cfg["models"]),
           "rows": test_rows, "alpha": alpha}
    ref = pd.read_csv(resolve("results/tables/trust_eval.csv"))
    ref = ref[ref.group == "all"].set_index(["model", "setting", "method", "metric"]).estimate
    n_checked = 0
    for m in cfg["models"]:
        cal = {c: load_predictions(f"calaug/{m}_{c}", "val", C) for c in copies}
        _, Yv, Lv = load_predictions(m, "val", C)
        Lp = np.concatenate([cal[c][2] for c in copies]); Yp = np.concatenate([cal[c][1] for c in copies])
        std = QualityAwareConformal(alpha, None).fit(Lv, Yv, q_cal["clean"])
        qa = QualityAwareConformal(alpha, cfg["sqi_bins"]).fit(Lp, Yp, qp)
        out["sqi_cuts"] = qa.bins_.cuts_
        T = temps.loc[m, [f"T_{c}" for c in C]].values.astype(float)
        for s in settings:
            df, Y, L = load_predictions(f"corrupt/{m}_{s}", "test", C)
            assert np.array_equal(meta.loc[df.index, "row"].values, test_rows)
            q, nflat = qt[s], qt[s + "__nflat"]
            s_std, _ = std.predict(L, q)
            s_qa, ab = qa.predict(L, q, nflat)
            out[f"{m}/{s}/logit"] = L.astype(np.float32)
            out[f"{m}/{s}/prob"] = (1 / (1 + np.exp(-L / T))).astype(np.float32)
            out[f"{m}/{s}/std"] = answer_codes(s_std)
            out[f"{m}/{s}/trust"] = answer_codes(s_qa)
            if m == cfg["models"][0]:
                out[f"q/{s}"], out[f"nflat/{s}"], out[f"abstain/{s}"] = q.astype(np.float32), nflat.astype(np.int8), ab
                if s == "clean":
                    out["ecg_id"], out["Y"] = df.index.values, Y.astype(np.int8)
                    out["patient_id"], out["age"], out["sex"] = df.patient_id.values, df.age.values, df.sex.values
            # sanity: cached answers reproduce the reported coverage
            for meth, sets, keep in [("baseline", s_std, np.ones(len(Y), bool)), ("qa+guard", s_qa, ~ab)]:
                if keep.sum() == 0:
                    continue
                cov = cf.set_stats(sets, Y)["covered"].astype(float)[keep].mean()
                r = ref.get((m, s, meth, "coverage"))
                assert r is not None and abs(cov - r) < 1e-4, (m, s, meth, cov, r)
                n_checked += 1
    d = resolve("data/processed/demo"); d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / "cache.npz", **out)
    print(f"cache written: {d / 'cache.npz'} ({(d / 'cache.npz').stat().st_size / 1e6:.1f} MB); "
          f"{n_checked} coverage values match trust_eval.csv")


if __name__ == "__main__":
    main()
