"""Phase 4 (RQ2): calibration of every model, before and after temperature scaling.

Usage: uv run python scripts/40_calibration.py [--config configs/calibration.yaml]
Protocol: per-class temperatures are fit on fold 9 (calibration fold, never used for
training or model selection) and applied to fold 10. AUROC is asserted unchanged.
Outputs:
  results/tables/phase4_calibration.csv            test ECE/aECE/Brier/NLL, raw vs TS, bias-corrected estimates + basic patient-bootstrap CIs (plug-in kept)
  results/tables/phase4_calibration_deltas.csv     paired deltas: TS - raw per model, and model pairs
  results/tables/phase4_temperatures.csv           fitted T per model x class
  results/tables/phase4_calibration_subgroups.csv  test ECE by sex and age bin, raw vs TS
  results/predictions/<model>_ts_{val,test}.csv    temperature-scaled predictions (for Phases 5-6)
  results/figures/phase4_reliability.{pdf,png}            pooled over classes, one panel per model
  results/figures/phase4_reliability_per_class.{pdf,png}  model x class grid
  results/figures/phase4_subgroup_ece.{pdf,png}           macro ECE by sex / age bin after TS, 95% CI
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from itertools import combinations

from ecgcp.eval.calibration import (TemperatureScaler, bootstrap_calibration_many, calibration_metrics,
                                    paired_delta, reliability_curve, summarize)
from ecgcp.eval.plotting import CLASS_COLORS, PALETTE, savefig, set_style
from ecgcp.eval.predictions import load_predictions, save_predictions
from ecgcp.utils.common import load_config, log_run, resolve

LABELS = {"lgbm": "LightGBM", "resnet1d": "xResNet1d", "hubert": "HuBERT-ECG probe",
          "hubert_amp": "HuBERT-ECG + amp."}
COLORS = {"lgbm": PALETTE[6], "resnet1d": PALETTE[5], "hubert": PALETTE[7], "hubert_amp": PALETTE[3]}
sig = lambda z: 1 / (1 + np.exp(-z))


def as_frame(df, Y, C):
    f = df[["patient_id", "strat_fold", "sex", "age", "age_bin"]].copy()
    for k, c in enumerate(C):
        f[c] = Y[:, k]
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/calibration.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(cfg["data_config"])
    C = dcfg["classes"]
    fit_fold, eval_fold = dcfg["splits"]["val_folds"], dcfg["splits"]["test_folds"]
    nb = cfg["bootstrap"]["n_boot"]

    temps, subs, curves, Ps, ref = [], [], {}, {}, None
    for m in cfg["models"]:
        dv, Yv, Lv = load_predictions(m, cfg["fit_split"], C)
        dt, Yt, Lt = load_predictions(m, cfg["eval_split"], C)
        assert dv.strat_fold.isin(fit_fold).all() and dt.strat_fold.isin(eval_fold).all(), "wrong folds"
        assert not set(dv.patient_id) & set(dt.patient_id), "patient overlap between fit and eval folds"
        if ref is None:
            ref, Y_ref = dt, Yt
        assert dt.index.equals(ref.index) and (Yt == Y_ref).all(), f"{m}: test rows differ"
        ts = TemperatureScaler(tuple(cfg["log_t_bounds"])).fit(Lv, Yv)
        assert not ts.at_bound_.any(), f"{m}: temperature at search bound"
        Lt_ts, Lv_ts = ts.transform(Lt), ts.transform(Lv)
        for k in range(len(C)):
            assert abs(roc_auc_score(Yt[:, k], Lt[:, k]) - roc_auc_score(Yt[:, k], Lt_ts[:, k])) < 1e-12
        save_predictions(f"{m}_ts", "val", as_frame(dv, Yv, C), Lv_ts, C)
        save_predictions(f"{m}_ts", "test", as_frame(dt, Yt, C), Lt_ts, C)
        temps.append({"model": m, **{f"T_{c}": t for c, t in zip(C, ts.T_)}})
        for state, L in [("raw", Lt), ("ts", Lt_ts)]:
            P = sig(L)
            curves[(m, state)] = Ps[(m, state)] = P
        curves[(m, "Y")] = Yt

    # one bootstrap over all prediction sets -> every comparison below is paired
    point, boots = bootstrap_calibration_many(Y_ref, Ps, ref.patient_id.values, C, n_boot=nb,
                                              seed=cfg["seed"], n_bins=cfg["ece_bins"])
    # subgroups: bias-corrected macro ECE with patient-bootstrap CI (paired across models/states
    # within a group) + calibration-in-the-large (mean predicted - observed prevalence) per class
    for var in cfg["subgroups"]:
        for g, idx in ref.groupby(var).indices.items():
            Pg = {k: P[idx] for k, P in Ps.items()}
            gp, gb = bootstrap_calibration_many(Y_ref[idx], Pg, ref.patient_id.values[idx], C,
                                                n_boot=nb, seed=cfg["seed"], n_bins=cfg["ece_bins"])
            for (m, st), P in Pg.items():
                sm = summarize({"ece_macro": gp[(m, st)]["ece_macro"]}, {"ece_macro": gb[(m, st)]["ece_macro"]}).iloc[0]
                subs.append({"model": m, "state": st, "group_var": var, "group": g, "n": len(idx),
                             "n_patients": ref.patient_id.iloc[idx].nunique(),
                             **{f"n_pos_{c}": int(Y_ref[idx, k].sum()) for k, c in enumerate(C)},
                             "ece_macro_plugin": sm.plugin, "ece_macro": sm.estimate,
                             "ece_macro_ci_low": sm.ci_low, "ece_macro_ci_high": sm.ci_high,
                             **{f"citl_{c}": float(P[:, k].mean() - Y_ref[idx, k].mean()) for k, c in enumerate(C)}})

    rows = []
    for (m, st) in Ps:
        for met, r in summarize(point[(m, st)], boots[(m, st)]).iterrows():
            rows.append({"model": m, "state": st, "metric": met, **r.to_dict()})
    mets = list(point[next(iter(Ps))])
    deltas = []
    for m in cfg["models"]:
        d = paired_delta(point[(m, "ts")], boots[(m, "ts")], point[(m, "raw")], boots[(m, "raw")], mets)
        deltas.append(d.assign(comparison="ts_minus_raw", model_a=m, model_b=m, state="-").reset_index())
    macro = [x for x in mets if x.endswith("_macro")]
    for st in ("raw", "ts"):
        for a, b in combinations(cfg["models"], 2):
            d = paired_delta(point[(a, st)], boots[(a, st)], point[(b, st)], boots[(b, st)], macro)
            deltas.append(d.assign(comparison="model_a_minus_model_b", model_a=a, model_b=b, state=st).reset_index())
    deltas = pd.concat(deltas)[["comparison", "model_a", "model_b", "state", "metric", "plugin_delta", "delta", "ci_low", "ci_high", "p_two_sided"]]

    tab = resolve("results/tables")
    res = pd.DataFrame(rows)
    res.round(5).to_csv(tab / "phase4_calibration.csv", index=False)
    deltas.round(5).to_csv(tab / "phase4_calibration_deltas.csv", index=False)
    pd.DataFrame(temps).round(4).to_csv(tab / "phase4_temperatures.csv", index=False)
    pd.DataFrame(subs).round(5).to_csv(tab / "phase4_calibration_subgroups.csv", index=False)

    def ci(m, st, met):
        r = res[(res.model == m) & (res.state == st) & (res.metric == met)].iloc[0]
        return f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}] (plug-in {r.plugin:.3f})"

    print("TEST (fold 10) calibration; temperatures fit on fold 9")
    for m in cfg["models"]:
        print(f"{LABELS[m]:18s} ECE raw {ci(m, 'raw', 'ece_macro')} -> TS {ci(m, 'ts', 'ece_macro')} | "
              f"NLL {ci(m, 'raw', 'nll_macro')} -> {ci(m, 'ts', 'nll_macro')}")
        d = deltas[(deltas.comparison == "ts_minus_raw") & (deltas.model_a == m) & (deltas.metric == "ece_macro")].iloc[0]
        print(f"    TS effect on ECE: {d.delta:+.3f} [{d.ci_low:+.3f}, {d.ci_high:+.3f}] p={d.p_two_sided:.3f}")
        t = temps[cfg['models'].index(m)]
        print("    T: " + "  ".join(f"{c} {t['T_' + c]:.2f}" for c in C)
              + "  | per-class ECE raw: " + " ".join(f"{c} {res[(res.model == m) & (res.state == 'raw') & (res.metric == 'ece_' + c)].estimate.iloc[0]:.3f}" for c in C))

    print("Model pairs, macro ECE after TS (a - b):")
    for r in deltas[(deltas.comparison != "ts_minus_raw") & (deltas.state == "ts") & (deltas.metric.isin(["ece_macro", "nll_macro"]))].itertuples():
        print(f"    {r.model_a:10s} - {r.model_b:10s} {r.metric:10s} {r.delta:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}] p={r.p_two_sided:.3f}")

    # figures
    set_style()
    nbins = cfg["reliability_bins"]
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.5), sharex=True, sharey=True)
    for ax, m in zip(axes.flat, cfg["models"]):
        y = curves[(m, "Y")].ravel()
        ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls=":")
        for st, ls, mk, mfc in [("raw", "--", "o", "white"), ("ts", "-", "o", COLORS[m])]:
            mp, fy, _ = reliability_curve(y, curves[(m, st)].ravel(), nbins)
            ax.plot(mp, fy, ls=ls, lw=1.5, color=COLORS[m], marker=mk, ms=3.5, mfc=mfc, mec=COLORS[m],
                    label=f"{'raw' if st == 'raw' else 'temp. scaled'} (macro ECE {res[(res.model == m) & (res.state == st) & (res.metric == 'ece_macro')].estimate.iloc[0]:.3f})")
        ax.set_title(LABELS[m], fontsize=8)
        ax.legend(fontsize=5.5, loc="upper left", frameon=False)
        ax.set_aspect("equal")
    for ax in axes[1]:
        ax.set_xlabel("Predicted probability")
    for ax in axes[:, 0]:
        ax.set_ylabel("Observed frequency")
    fig.suptitle("Reliability on test (pooled over 5 classes)", fontsize=8.5)
    savefig(fig, "phase4_reliability")

    fig, axes = plt.subplots(len(cfg["models"]), len(C), figsize=(7.0, 5.8), sharex=True, sharey=True)
    for i, m in enumerate(cfg["models"]):
        Y = curves[(m, "Y")]
        for k, c in enumerate(C):
            ax = axes[i, k]
            ax.plot([0, 1], [0, 1], color="0.6", lw=0.8, ls=":")
            for st, ls, mfc in [("raw", "--", "white"), ("ts", "-", CLASS_COLORS[c])]:
                mp, fy, _ = reliability_curve(Y[:, k], curves[(m, st)][:, k], nbins)
                ax.plot(mp, fy, ls=ls, lw=1.2, color=CLASS_COLORS[c], marker="o", ms=2.5, mfc=mfc, mec=CLASS_COLORS[c])
            if i == 0:
                ax.set_title(c, fontsize=8)
            if k == 0:
                ax.set_ylabel(LABELS[m], fontsize=7)
            if i == len(cfg["models"]) - 1:
                ax.set_xlabel("Predicted", fontsize=7)
    fig.suptitle("Reliability per class on test (dashed = raw, solid = temperature scaled)", fontsize=8.5)
    savefig(fig, "phase4_reliability_per_class")

    sub = pd.DataFrame(subs)
    sub = sub[sub.state == "ts"]
    order = [("sex", 0, "Male"), ("sex", 1, "Female")] + [("age_bin", a, a.replace(">=", "\u2265")) for a in dcfg["age_labels"]]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    off = np.linspace(-0.27, 0.27, len(cfg["models"]))
    for j, m in enumerate(cfg["models"]):
        for i, (var, g, _) in enumerate(order):
            r = sub[(sub.model == m) & (sub.group_var == var) & (sub.group.astype(str) == str(g))].iloc[0]
            ax.errorbar(i + off[j], r.ece_macro, yerr=[[r.ece_macro - r.ece_macro_ci_low], [r.ece_macro_ci_high - r.ece_macro]],
                        fmt="o", ms=3.5, color=COLORS[m], elinewidth=1.2, capsize=0, label=LABELS[m] if i == 0 else None)
    ax.axvline(1.5, color="0.8", lw=0.8)
    ns = [int(sub[(sub.group_var == v) & (sub.group.astype(str) == str(g))].n.iloc[0]) for v, g, _ in order]
    ax.set_xticks(range(len(order)), [f"{lab}\nn={n}" for (_, _, lab), n in zip(order, ns)], fontsize=6.5)
    ax.set_ylabel("Macro ECE (bias-corrected)")
    ax.set_ylim(bottom=0)
    ax.set_title("Calibration by subgroup after temperature scaling", fontsize=8)
    ax.legend(fontsize=5.5, ncol=2, loc="upper left", frameon=False)
    savefig(fig, "phase4_subgroup_ece")

    log_run("calibration", cfg, {f"{r.model}_{r.state}_{r.metric}": round(r.estimate, 4)
                                 for r in res.itertuples() if r.metric.endswith("_macro")}, seed=cfg["seed"])


if __name__ == "__main__":
    main()
