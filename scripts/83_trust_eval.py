"""Evaluate quality-aware conformal + input guard against the label-conditional baseline.

Usage: uv run python scripts/83_trust_eval.py
Calibration: fold 9 (clean) for the baseline; fold 9 + noise-augmented copies for the others.
Test: fold 10 under every corruption setting (noise = seen corruption type; wander = unseen;
zeroed lead = guard), and the clean test split by technician quality flags (real noise, unseen).
Methods (all label-conditional, alpha = 0.1):
  baseline     label-conditional (scripts/50), clean fold 9
  aug          + noise-augmented calibration pool, no quality bins          (ablation)
  qa           + Mondrian over label-free signal-quality bins               (proposed)
  qa+guard     + re-record when a lead is flat                              (proposed, deployed form)
Outputs: results/tables/trust_eval.csv, results/figures/trust_coverage.{pdf,png}
"""
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecgcp.data import corruptions as cr
from ecgcp.data.splits import load_meta
from ecgcp.eval import conformal as cf
from ecgcp.eval.plotting import PALETTE, savefig, set_style
from ecgcp.eval.predictions import load_predictions
from ecgcp.quality import sqi
from ecgcp.quality.trust import QualityAwareConformal
from ecgcp.utils.common import load_config, resolve

LBL = {"lgbm": "LightGBM", "resnet1d": "xResNet1d", "hubert": "HuBERT-ECG probe", "hubert_amp": "HuBERT-ECG + amp."}
METH = {"baseline": ("Label-cond. baseline", "0.55", "--"), "aug": ("+ augmented calibration", PALETTE[3], ":"),
        "qa+guard": ("+ quality bins + guard (proposed)", PALETTE[5], "-")}


def main():
    cfg = load_config("configs/trust.yaml")
    dcfg = load_config(cfg["data_config"])
    ccfg = load_config("configs/corruptions.yaml")
    C, alpha, K = dcfg["classes"], cfg["alpha"], len(dcfg["classes"])
    meta = load_meta(dcfg)
    qdir = resolve(cfg["out_dir"])
    qm = pickle.load(open(qdir / "quality_model.pkl", "rb"))
    cal_rows = np.load(qdir / "cal" / "rows.npy")
    copies = ["clean"] + [f"aug{c}" for c in range(cfg["augment"]["copies"])]
    q_cal, flat_cal = {}, {}
    for c in copies:
        D, _, _ = sqi.compute(np.load(qdir / "cal" / f"{c}.npy", mmap_mode="r"), fs=cfg["fs"])
        q_cal[c], flat_cal[c] = qm.score(sqi.model_inputs(D)), D[..., 4].sum(1)
    assert all((flat_cal[c] == 0).all() for c in copies), "flat leads in the calibration pool"
    qt = dict(np.load(qdir / "sqi_corrupt.npz"))
    test_rows = np.load(resolve(ccfg["out_dir"]) / "rows.npy")
    settings = cr.settings(ccfg)

    rows, boots = [], {}
    for m in cfg["models"]:
        cal = {c: load_predictions(f"calaug/{m}_{c}", "val", C) for c in copies}
        for c in copies:
            assert np.array_equal(meta.loc[cal[c][0].index, "row"].values, cal_rows)
        _, Yv, Lv = load_predictions(m, "val", C)
        assert np.abs(cal["clean"][2] - Lv).max() < 5e-3, "clean calibration copy does not reproduce the saved fold-9 logits"
        Lp = np.concatenate([cal[c][2] for c in copies]); Yp = np.concatenate([cal[c][1] for c in copies])
        qp = np.concatenate([q_cal[c] for c in copies])
        fitted = {"baseline": QualityAwareConformal(alpha, None).fit(Lv, Yv, q_cal["clean"]),
                  "aug": QualityAwareConformal(alpha, None).fit(Lp, Yp, qp),
                  "qa": QualityAwareConformal(alpha, cfg["sqi_bins"]).fit(Lp, Yp, qp)}
        W = None
        for s in settings:
            df, Y, L = load_predictions(f"corrupt/{m}_{s['name']}", "test", C)
            assert np.array_equal(meta.loc[df.index, "row"].values, test_rows)
            if W is None:
                W = cf.patient_bootstrap_weights(df.patient_id.values, cfg["n_boot"], cfg["seed"])
            q, nflat = qt[s["name"]], qt[s["name"] + "__nflat"]
            flags = meta.loc[df.index, cfg["quality_flags"]].astype(bool).any(axis=1).values
            groups = {"all": np.ones(len(Y), bool)}
            if s["kind"] == "clean":
                groups.update({"tech_flagged": flags, "tech_unflagged": ~flags})
            for meth in ["baseline", "aug", "qa", "qa+guard"]:
                sets, ab = fitted[meth.replace("+guard", "")].predict(L, q, nflat if meth.endswith("guard") else None)
                st = cf.set_stats(sets, Y)
                cov, amb = st["covered"].astype(float), st["ambiguous"].astype(float)
                for gname, gm in groups.items():
                    keep = gm & ~ab
                    res = {"abstain": (ab[gm].mean(), (W[:, gm] @ ab[gm]) / W[:, gm].sum(1))}
                    if keep.sum() > 0:
                        Wk = W * keep
                        res["coverage"] = (cov[keep].mean(), (Wk @ cov.mean(1)) / Wk.sum(1))
                        res["ambiguous"] = (amb[keep].mean(), (Wk @ amb.mean(1)) / Wk.sum(1))
                        pc = []
                        for k in range(K):
                            w = Wk * Y[:, k]
                            pc.append(((cov[:, k] * Y[:, k] * keep).sum() / max((Y[:, k] * keep).sum(), 1), (w @ cov[:, k]) / w.sum(1).clip(1e-12)))
                        res["disease_coverage"] = (np.mean([p[0] for p in pc]), np.mean([p[1] for p in pc], 0))
                    for met, (est, b) in res.items():
                        boots[(m, s["name"], gname, meth, met)] = (est, b)
                        lo, hi = np.quantile(b, [0.025, 0.975])
                        rows.append({"model": m, "setting": s["name"], "kind": s["kind"], "group": gname, "method": meth,
                                     "metric": met, "estimate": est, "ci_low": lo, "ci_high": hi, "n": int(gm.sum())})
    R = pd.DataFrame(rows)
    R.round(5).to_csv(resolve("results/tables/trust_eval.csv"), index=False)
    drows = []
    for (m, sname, g, meth, met), (est, b) in boots.items():
        if meth != "qa+guard" or met == "abstain" or (m, sname, g, "baseline", met) not in boots:
            continue
        e0, b0 = boots[(m, sname, g, "baseline", met)]
        d = b - b0
        drows.append({"model": m, "setting": sname, "group": g, "metric": met, "delta": est - e0,
                      "ci_low": np.quantile(d, 0.025), "ci_high": np.quantile(d, 0.975),
                      "p_two_sided": max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d))})
    D = pd.DataFrame(drows)
    D.round(5).to_csv(resolve("results/tables/trust_eval_deltas.csv"), index=False)
    print("paired change, proposed (qa+guard) minus label-conditional baseline, 95% CI:")
    for sname in ["clean", "noise_snr5", "noise_snr0", "wander_1mV"]:
        for m in cfg["models"]:
            r = D[(D.model == m) & (D.setting == sname) & (D.group == "all")].set_index("metric")
            print(f"  {sname:11s} {m:10s} " + "  ".join(
                f"{met} {r.loc[met, 'delta']:+.3f} [{r.loc[met, 'ci_low']:+.3f},{r.loc[met, 'ci_high']:+.3f}]"
                for met in ["coverage", "disease_coverage", "ambiguous"]))

    v = lambda m, s, meth, met, g="all": R[(R.model == m) & (R.setting == s) & (R.method == meth) & (R.metric == met) & (R.group == g)]
    show = ["clean", "noise_snr10", "noise_snr5", "noise_snr0", "wander_0.5mV", "wander_1mV", "zero_AVR", "zero_V2"]
    for met in ["disease_coverage", "coverage", "ambiguous", "abstain"]:
        print(f"\n{met}: " + "  ".join(f"{s:>12s}" for s in show))
        for m in cfg["models"]:
            for meth in ["baseline", "aug", "qa", "qa+guard"]:
                vals = []
                for s in show:
                    r = v(m, s, meth, met)
                    vals.append(f"{r.estimate.iloc[0]:12.3f}" if len(r) else f"{'—':>12s}")
                print(f"  {m:10s} {meth:9s} " + "  ".join(vals))
    print("\nreal technician-flagged noise (clean test), coverage | disease coverage | ambiguous:")
    for m in cfg["models"]:
        for meth in ["baseline", "qa+guard"]:
            r = [v(m, "clean", meth, met, "tech_flagged").estimate.iloc[0] for met in ["coverage", "disease_coverage", "ambiguous"]]
            print(f"  {m:10s} {meth:9s} {r[0]:.3f} | {r[1]:.3f} | {r[2]:.3f}")

    set_style()
    noise = ["clean"] + [f"noise_snr{x:g}" for x in ccfg["noise_snr_db"]]
    wand = ["clean"] + [f"wander_{x:g}mV" for x in ccfg["wander_mv"]]
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.9), sharey="row")
    fig.subplots_adjust(hspace=0.55, wspace=0.12)
    for j, m in enumerate(cfg["models"]):
        for i, (names, ticks, xl) in enumerate([(noise, ["clean"] + [f"{x:g}" for x in ccfg["noise_snr_db"]], "noise SNR (dB; seen type)"),
                                                (wand, ["0"] + [f"{x:g}" for x in ccfg["wander_mv"]], "wander (mV; unseen type)")]):
            ax = axes[i, j]
            ax.axhline(1 - alpha, color="0.35", lw=0.8, ls="--")
            for meth, (lab, col, ls) in METH.items():
                e = [v(m, n, meth, "disease_coverage").iloc[0] for n in names]
                ax.errorbar(range(len(names)), [r.estimate for r in e],
                            yerr=[[r.estimate - r.ci_low for r in e], [r.ci_high - r.estimate for r in e]],
                            color=col, ls=ls, marker="o", ms=2.5, lw=1.2, elinewidth=0.7, capsize=0, label=lab if (i == 0 and j == 0) else None)
            ax.set_xticks(range(len(names)), ticks, fontsize=6)
            ax.set_xlabel(xl, fontsize=6)
            ax.tick_params(axis="y", labelsize=6)
            if i == 0:
                ax.set_title(LBL[m], fontsize=7.5)
        axes[0, 0].set_ylabel("disease coverage", fontsize=6.5); axes[1, 0].set_ylabel("disease coverage", fontsize=6.5)
    fig.legend(fontsize=6, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Coverage of present diseases under corruption (target 90%, dashed)", fontsize=8, y=1.04)
    savefig(fig, "trust_coverage")


if __name__ == "__main__":
    main()
