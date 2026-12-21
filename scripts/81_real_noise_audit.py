"""Real-noise audit: does the clean-fitted conformal guarantee hold on recordings technicians flagged as noisy?

Usage: uv run python scripts/81_real_noise_audit.py
Uses the existing models and conformal thresholds from scripts/50 (fold 9); evaluates fold 10 split two ways:
  - technician flags: any quality flag vs none (and static noise / baseline drift separately)
  - label-free SQI quartiles (cut points from fold 9 scores, never from the test fold)
Patient-bootstrap CIs; differences are computed on the same resamples.
Output: results/tables/trust_real_noise_audit.csv
"""
import numpy as np
import pandas as pd

from ecgcp.data.splits import load_meta
from ecgcp.eval import conformal as cf
from ecgcp.eval.predictions import load_predictions
from ecgcp.utils.common import load_config, resolve


def group_stats(name, masks, Y, L, sets_m, sets_l, W):
    """masks: {group: bool (N,)} -> rows of point estimates + CI per metric."""
    cov_m = cf.set_stats(sets_m, Y)["covered"].astype(float)
    st_l = cf.set_stats(sets_l, Y)
    cov_l, amb = st_l["covered"].astype(float), st_l["ambiguous"].astype(float)
    K = Y.shape[1]
    out = {}
    for g, mk in masks.items():
        Wg = W * mk
        au = np.mean([cf.weighted_auroc_boot(Y[:, k], L[:, k], Wg) for k in range(K)], 0)
        au0 = np.mean([cf.weighted_auroc_boot(Y[:, k], L[:, k], mk[None].astype(float))[0] for k in range(K)])
        m = lambda v: ((v * mk).sum() / mk.sum(), (Wg @ v) / Wg.sum(1))
        pos = []
        for k in range(K):
            wk = Wg * Y[:, k]
            pos.append(((cov_l[:, k] * Y[:, k] * mk).sum() / (Y[:, k] * mk).sum(), (wk @ cov_l[:, k]) / wk.sum(1)))
        out[g] = {"n": int(mk.sum()), "auroc_macro": (au0, au), "marginal_coverage": m(cov_m.mean(1)),
                  "labelcond_disease_coverage": (np.mean([p[0] for p in pos]), np.mean([p[1] for p in pos], 0)),
                  "labelcond_ambiguous": m(amb.mean(1))}
    return out


def main():
    cfg = load_config("configs/trust.yaml")
    dcfg = load_config(cfg["data_config"])
    C, alpha = dcfg["classes"], cfg["alpha"]
    meta = load_meta(dcfg)
    q = np.load(resolve(cfg["out_dir"]) / "sqi_all.npz")["score"]
    rows = []
    for m in cfg["models"]:
        _, Yv, Lv = load_predictions(m, "val", C)
        dt, Y, L = load_predictions(m, "test", C)
        mt = meta.loc[dt.index]
        assert set(mt.strat_fold) == {10} and set(meta.loc[_.index, "strat_fold"]) == {9}
        W = cf.patient_bootstrap_weights(dt.patient_id.values, cfg["n_boot"], cfg["seed"])
        sets_m = cf.predict_sets(L, cf.fit_marginal(Lv, Yv, alpha))
        sets_l = cf.predict_sets(L, *cf.label_conditional_q(cf.fit_label_conditional(Lv, Yv, alpha), None, len(L), len(C)))
        flags = mt[cfg["quality_flags"]].astype(bool)
        cuts = np.quantile(q[meta.loc[_.index, "row"].values], [0.25, 0.5, 0.75])      # fold 9 cut points
        qb = np.digitize(q[mt.row.values], cuts)
        splits = {"tech_flag": {"none": ~flags.any(axis=1).values, "any": flags.any(axis=1).values},
                  "static_noise": {"no": ~flags.q_static_noise.values, "yes": flags.q_static_noise.values},
                  "baseline_drift": {"no": ~flags.q_baseline_drift.values, "yes": flags.q_baseline_drift.values},
                  "sqi_quartile": {f"Q{i + 1}": qb == i for i in range(4)}}
        for split, masks in splits.items():
            res = group_stats(split, masks, Y, L, sets_m, sets_l, W)
            keys = list(masks)
            for g in keys:
                for met in ["auroc_macro", "marginal_coverage", "labelcond_disease_coverage", "labelcond_ambiguous"]:
                    est, b = res[g][met]
                    lo, hi = np.quantile(b, [0.025, 0.975])
                    row = {"model": m, "split": split, "group": g, "n": res[g]["n"], "metric": met,
                           "estimate": est, "ci_low": lo, "ci_high": hi}
                    if g != keys[0]:
                        e0, b0 = res[keys[0]][met]
                        d = b - b0
                        row.update(delta_vs_first=est - e0, delta_ci_low=np.quantile(d, 0.025), delta_ci_high=np.quantile(d, 0.975),
                                   delta_p=max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d)))
                    rows.append(row)
    R = pd.DataFrame(rows)
    R.round(5).to_csv(resolve("results/tables/trust_real_noise_audit.csv"), index=False)
    for split in ["tech_flag", "sqi_quartile"]:
        print(f"\n{split}:")
        for m in cfg["models"]:
            r = R[(R.model == m) & (R.split == split)]
            line = []
            for g in r.group.unique():
                v = r[r.group == g].set_index("metric")
                line.append(f"{g}(n={v.n.iloc[0]}) AUROC {v.loc['auroc_macro','estimate']:.3f} cov {v.loc['marginal_coverage','estimate']:.3f} "
                            f"dis {v.loc['labelcond_disease_coverage','estimate']:.3f}")
            print(f"  {m:10s} " + " | ".join(line))
    d = R[R.delta_vs_first.notna() & R.group.isin(["any", "Q4"])]
    print("\nworst group minus best-quality group (95% CI):")
    for r in d.itertuples():
        print(f"  {r.model:10s} {r.split:12s} {r.metric:28s} {r.delta_vs_first:+.3f} [{r.delta_ci_low:+.3f}, {r.delta_ci_high:+.3f}] p={r.delta_p:.3f}")


if __name__ == "__main__":
    main()
