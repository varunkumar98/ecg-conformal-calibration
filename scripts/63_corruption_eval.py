"""Phase 6d (RQ4): accuracy, calibration and conformal coverage under test-time corruptions.

Usage: uv run python scripts/63_corruption_eval.py [--config configs/corruptions.yaml]
Everything fit on clean data stays fixed: models, temperatures (Phase 4, clean fold 9) and
conformal thresholds (clean fold 9). Only the test signals change.
Outputs:
  results/tables/phase6_corruption_metrics.csv   model x setting x metric, patient-bootstrap CIs
  results/tables/phase6_corruption_deltas.csv    paired change vs clean (same resamples)
  results/figures/phase6_noise_wander.{pdf,png}
  results/figures/phase6_zero_lead.{pdf,png}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecgcp.data import corruptions as cr
from ecgcp.eval import conformal as cf
from ecgcp.eval.plotting import PALETTE, savefig, set_style
from ecgcp.eval.predictions import load_predictions
from ecgcp.utils.common import load_config, log_run, resolve

LABELS = {"lgbm": "LightGBM", "resnet1d": "xResNet1d", "hubert": "HuBERT-ECG probe", "hubert_amp": "HuBERT-ECG + amp."}
COLORS = {"lgbm": PALETTE[6], "resnet1d": PALETTE[5], "hubert": PALETTE[7], "hubert_amp": PALETTE[3]}
sig = lambda z: 1 / (1 + np.exp(-z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/corruptions.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(cfg["data_config"])
    C, alpha, K = dcfg["classes"], cfg["alpha"], len(dcfg["classes"])
    settings = cr.settings(cfg)
    temps = pd.read_csv(resolve("results/tables/phase4_temperatures.csv")).set_index("model")

    rows, boots, W = [], {}, None
    for m in cfg["models"]:
        dv, Yv, Lv = load_predictions(m, "val", C)                       # clean fold 9
        T = temps.loc[m, [f"T_{c}" for c in C]].values.astype(float)
        q_marg = cf.fit_marginal(Lv, Yv, alpha)
        q0, q1 = cf.label_conditional_q(cf.fit_label_conditional(Lv, Yv, alpha), None, 1, K)
        for s in settings:
            df, Y, L = load_predictions(f"corrupt/{m}_{s['name']}", "test", C)
            if W is None:
                ref = df
                W = cf.patient_bootstrap_weights(df.patient_id.values, cfg["bootstrap"]["n_boot"], cfg["seed"])
            assert df.index.equals(ref.index)
            P = sig(L / T)
            res = {}
            au = np.stack([cf.weighted_auroc_boot(Y[:, k], L[:, k], W) for k in range(K)], 1)
            ones = np.ones((1, len(Y)))
            au0 = np.array([cf.weighted_auroc_boot(Y[:, k], L[:, k], ones)[0] for k in range(K)])
            res["auroc_macro"] = (au0.mean(), au.mean(1))
            for k, c in enumerate(C):
                res[f"auroc_{c}"] = (au0[k], au[:, k])
            ece = np.stack([cf.weighted_ece_boot(Y[:, k], P[:, k], W) for k in range(K)], 1).mean(1)
            ece0 = np.mean([cf.weighted_ece_boot(Y[:, k], P[:, k], ones)[0] for k in range(K)])
            res["ece_macro_ts"] = (ece0, ece)
            for meth, sets in [("marginal", cf.predict_sets(L, q_marg)), ("label_cond", cf.predict_sets(L, q0, q1))]:
                st = cf.set_stats(sets, Y)
                cov = st["covered"].astype(float)
                res[f"{meth}_coverage"] = (cov.mean(), (W @ cov.mean(1)) / W.sum(1))
                res[f"{meth}_ambiguous"] = (st["ambiguous"].mean(), (W @ st["ambiguous"].mean(1)) / W.sum(1))
                pos_cov = []
                for k, c in enumerate(C):
                    w = W * Y[:, k]
                    b = (w @ cov[:, k]) / w.sum(1)
                    res[f"{meth}_coverage_pos_{c}"] = (cov[Y[:, k] == 1, k].mean(), b)
                    pos_cov.append(res[f"{meth}_coverage_pos_{c}"])
                res[f"{meth}_coverage_pos_macro"] = (np.mean([e for e, _ in pos_cov]), np.mean([b for _, b in pos_cov], 0))
            for met, (est, b) in res.items():
                boots[(m, s["name"], met)] = (est, b)
                if met.startswith("ece"):           # bias-corrected (see Phase 4)
                    r = 2 * est - b
                    e2, lo, hi = r.mean(), *np.quantile(r, [0.025, 0.975])
                else:
                    e2, (lo, hi) = est, np.quantile(b, [0.025, 0.975])
                rows.append({"model": m, "setting": s["name"], "kind": s["kind"], "level": s["level"],
                             "metric": met, "estimate": e2, "ci_low": lo, "ci_high": hi})

    R = pd.DataFrame(rows)
    deltas = []
    for (m, sname, met), (est, b) in boots.items():
        if sname == "clean":
            continue
        e0, b0 = boots[(m, "clean", met)]
        d, db = est - e0, b - b0
        if met.startswith("ece"):
            r = 2 * d - db; dd, lo, hi = r.mean(), *np.quantile(r, [0.025, 0.975]); dist = r
        else:
            dd, (lo, hi), dist = d, np.quantile(db, [0.025, 0.975]), db
        p = max(2 * min((dist <= 0).mean(), (dist >= 0).mean()), 1 / len(dist))
        deltas.append({"model": m, "setting": sname, "metric": met, "delta": dd, "ci_low": lo, "ci_high": hi, "p_two_sided": p})
    D = pd.DataFrame(deltas)
    tab = resolve("results/tables")
    R.round(5).to_csv(tab / "phase6_corruption_metrics.csv", index=False)
    D.round(5).to_csv(tab / "phase6_corruption_deltas.csv", index=False)

    v = lambda m, s, met: R[(R.model == m) & (R.setting == s) & (R.metric == met)].iloc[0]
    show = ["auroc_macro", "ece_macro_ts", "marginal_coverage", "label_cond_coverage_pos_macro", "label_cond_ambiguous"]
    print("columns: " + " | ".join(show))
    for s in [x["name"] for x in settings if x["kind"] != "zero_lead"]:
        print(f"\n{s}")
        for m in cfg["models"]:
            print(f"  {LABELS[m]:18s} " + " | ".join(f"{v(m, s, met).estimate:.3f}" for met in show))
    print("\nzero one lead: macro AUROC drop vs clean (worst 3 leads per model)")
    for m in cfg["models"]:
        z = D[(D.model == m) & (D.metric == "auroc_macro") & D.setting.str.startswith("zero_")].sort_values("delta")
        print(f"  {LABELS[m]:18s} " + "  ".join(f"{r.setting[5:]} {r.delta:+.3f}" for r in z.head(3).itertuples())
              + f"  | mean over leads {z.delta.mean():+.3f}")

    # figures
    set_style()
    panels = [("auroc_macro", "Macro AUROC"), ("ece_macro_ts", "Macro ECE"),
              ("marginal_coverage", "Coverage (split)"), ("label_cond_coverage_pos_macro", "Disease coverage\n(label-cond.)")]
    groups = [("noise", ["clean"] + [f"noise_snr{x:g}" for x in cfg["noise_snr_db"]], ["clean"] + [f"{x:g}" for x in cfg["noise_snr_db"]], "Gaussian noise SNR (dB)"),
              ("wander", ["clean"] + [f"wander_{x:g}mV" for x in cfg["wander_mv"]], ["0"] + [f"{x:g}" for x in cfg["wander_mv"]], "Baseline wander (mV)")]
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 4.6))
    fig.subplots_adjust(wspace=0.55, hspace=0.6)
    for gi, (_, names, ticks, xlabel) in enumerate(groups):
        for pj, (met, title) in enumerate(panels):
            ax = axes[gi, pj]
            for m in cfg["models"]:
                e = [v(m, n, met) for n in names]
                ax.errorbar(range(len(names)), [r.estimate for r in e],
                            yerr=[[r.estimate - r.ci_low for r in e], [r.ci_high - r.estimate for r in e]],
                            color=COLORS[m], marker="o", ms=3, lw=1.4, elinewidth=0.8, capsize=0,
                            label=LABELS[m] if (gi == 0 and pj == 0) else None)
            if "coverage" in met:
                ax.axhline(1 - alpha, color="0.35", lw=0.8, ls="--")
            ax.set_xticks(range(len(names)), ticks, fontsize=6.5)
            ax.tick_params(axis="y", labelsize=6.5)
            ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.2f"))
            ax.set_xlabel(xlabel, fontsize=6.5)
            if gi == 0:
                ax.set_title(title, fontsize=7.5)
    axes[0, 0].legend(fontsize=5, loc="lower left", frameon=False)
    fig.suptitle("Test-time corruptions; models, temperatures and conformal thresholds fit on clean data", fontsize=8, y=0.99)
    savefig(fig, "phase6_noise_wander")

    leads = [x["level"] for x in settings if x["kind"] == "zero_lead"]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.4))
    fig.subplots_adjust(hspace=0.55)
    for ax, (met, title, fmt) in zip(axes, [("auroc_macro", "Change in macro AUROC", "{:+.3f}"),
                                            ("marginal_coverage", "Change in split-conformal coverage", "{:+.3f}")]):
        M = np.array([[D[(D.model == m) & (D.setting == f"zero_{l}") & (D.metric == met)].delta.iloc[0] for l in leads]
                      for m in cfg["models"]])
        vmax = np.abs(M).max()
        im = ax.imshow(-M, cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, fmt.format(M[i, j]).replace("0.", "."), ha="center", va="center", fontsize=6,
                        color="white" if -M[i, j] > 0.6 * vmax else "0.15")
        ax.set_xticks(range(len(leads)), [l.replace("AV", "aV") for l in leads], fontsize=6)
        ax.set_yticks(range(len(cfg["models"])), [LABELS[m] for m in cfg["models"]], fontsize=6)
        ax.set_title(title + " when one lead is zeroed (vs clean)", fontsize=7.5)
        ax.grid(False)
    savefig(fig, "phase6_zero_lead")

    log_run("corruptions", cfg, {f"{r.model}_{r.setting}_{r.metric}": round(r.estimate, 4)
                                 for r in R[R.metric.isin(show)].itertuples()}, seed=cfg["seed"])


if __name__ == "__main__":
    main()
