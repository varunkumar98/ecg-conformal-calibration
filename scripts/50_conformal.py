"""Phase 5 (RQ3): does split conformal keep 90% coverage across subgroups, and does Mondrian fix it?

Usage: uv run python scripts/50_conformal.py [--config configs/conformal.yaml]
Protocol: every quantile is computed on fold 9 only and evaluated on fold 10. All sets are built
from raw logits, so fold 9 is never used twice. Per-class sets (marginal, Mondrian) would also be
identical for temperature-scaled logits (asserted below); joint max-score sets would not.
Outputs:
  results/tables/phase5_conformal_summary.csv    coverage / set size / ambiguity per model x method x class
  results/tables/phase5_conformal_subgroups.csv  the same within sex and age groups
  results/tables/phase5_quantiles.csv            fitted quantiles (logit-space thresholds)
  results/tables/phase5_efficiency_deltas.csv    paired model differences in ambiguity / positive coverage
  results/figures/phase5_subgroup_coverage.{pdf,png}
  results/figures/phase5_positive_coverage.{pdf,png}
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecgcp.eval import conformal as cf
from ecgcp.eval.plotting import PALETTE, savefig, set_style
from ecgcp.eval.predictions import load_predictions
from ecgcp.utils.common import load_config, log_run, resolve

LABELS = {"lgbm": "LightGBM", "resnet1d": "xResNet1d", "hubert": "HuBERT-ECG probe",
          "hubert_amp": "HuBERT-ECG + amp."}
COLORS = {"lgbm": PALETTE[6], "resnet1d": PALETTE[5], "hubert": PALETTE[7], "hubert_amp": PALETTE[3]}
METHOD_LABELS = {"marginal": "Split (marginal)", "mondrian_sex": "Mondrian by sex",
                 "mondrian_age": "Mondrian by age", "label_cond": "Label-conditional",
                 "label_age": "Label x age", "joint": "Joint (all labels)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/conformal.yaml")
    cfg = load_config(ap.parse_args().config)
    dcfg = load_config(cfg["data_config"])
    C, alpha = dcfg["classes"], cfg["alpha"]
    K = len(C)

    ref = None
    summary, subrows, qrows, stats = [], [], [], {}
    for m in cfg["models"]:
        dv, Yv, Lv = load_predictions(m, cfg["cal_split"], C)
        dt, Yt, Lt = load_predictions(m, cfg["eval_split"], C)
        assert dv.strat_fold.isin(dcfg["splits"]["val_folds"]).all()
        assert dt.strat_fold.isin(dcfg["splits"]["test_folds"]).all()
        assert not set(dv.patient_id) & set(dt.patient_id)
        if ref is None:
            ref, Y_ref = dt, Yt
            W = cf.patient_bootstrap_weights(dt.patient_id.values, cfg["bootstrap"]["n_boot"], cfg["seed"])
            cal_sizes = {v: dv[v].value_counts().to_dict() for v in cfg["subgroups"]}
        assert dt.index.equals(ref.index) and (Yt == Y_ref).all()
        _, _, Lv_ts = load_predictions(f"{m}_ts", cfg["cal_split"], C)
        _, _, Lt_ts = load_predictions(f"{m}_ts", cfg["eval_split"], C)

        for meth, spec in cfg["methods"].items():
            gvar, lab = spec["groups"], spec["label"]

            def build(Lc, Lte):
                if meth == "joint":
                    q = cf.fit_joint(Lc, Yv, alpha)
                    return q, cf.predict_sets(Lte, q)
                if lab:
                    qm = cf.fit_label_conditional(Lc, Yv, alpha, None if gvar is None else dv[gvar].values)
                    q0, q1 = cf.label_conditional_q(qm, None if gvar is None else dt[gvar].values, len(Lte), K)
                    return qm, cf.predict_sets(Lte, q0, q1)
                if gvar is None:
                    q = cf.fit_marginal(Lc, Yv, alpha)
                    return q, cf.predict_sets(Lte, q)
                qm = cf.fit_mondrian(Lc, Yv, dv[gvar].values, alpha)
                return qm, cf.predict_sets(Lte, cf.mondrian_q(qm, dt[gvar].values, K))
            q, sets = build(Lv, Lt)
            if meth != "joint":       # per-class sets are provably T-invariant; joint (max over classes) is not
                assert (sets == build(Lv_ts, Lt_ts)[1]).all(), f"{m}/{meth}: sets changed under temperature scaling"
            if isinstance(q, dict):
                for g, qq in q.items():
                    if isinstance(qq, tuple):
                        for l, ql in zip((0, 1), qq):
                            qrows.append({"model": m, "method": meth, "group": g, "label": l, **{f"q_{c}": v for c, v in zip(C, ql)}})
                    else:
                        qrows.append({"model": m, "method": meth, "group": g, **{f"q_{c}": v for c, v in zip(C, qq)}})
            else:
                qrows.append({"model": m, "method": meth, "group": "all",
                              **{f"q_{c}": v for c, v in zip(C, np.broadcast_to(q, (K,)))}})
            st = cf.set_stats(sets, Yt)
            stats[(m, meth)] = st

            def describe(mask):
                out = {}
                for name, x in [("coverage", st["covered"]), ("ambiguous", st["ambiguous"]),
                                ("empty", st["empty"]), ("size", st["size"])]:
                    e, lo, hi = cf.weighted_mean_ci(x, W, mask)
                    for k, c in enumerate(C):
                        out[(c, name)] = (e[k], lo[k], hi[k])
                    out[("macro", name)] = cf.weighted_mean_ci(x.mean(1), W, mask)
                for k, c in enumerate(C):          # coverage of the true label among positives
                    pm = (Yt[:, k] == 1) & (np.ones(len(Yt), bool) if mask is None else mask)
                    out[(c, "coverage_pos")] = cf.weighted_mean_ci(st["covered"][:, k], W, pm) if pm.sum() else (np.nan,) * 3
                    out[(c, "n_pos")] = (int(pm.sum()),) * 3
                out[("joint", "coverage")] = cf.weighted_mean_ci(st["joint_covered"], W, mask)
                return out

            def rows(d, **keys):
                res = []
                for (c, name), (e, lo, hi) in d.items():
                    res.append({**keys, "class": c, "stat": name, "estimate": e, "ci_low": lo, "ci_high": hi})
                return res

            summary += rows(describe(None), model=m, method=meth)
            for var in cfg["subgroups"]:
                for g in sorted(dt[var].unique(), key=str):
                    mask = (dt[var] == g).values
                    subrows += rows(describe(mask), model=m, method=meth, group_var=var, group=g, n=int(mask.sum()),
                                    n_cal=int(cal_sizes[var].get(g, 0)))

    tab = resolve("results/tables")
    S, G = pd.DataFrame(summary), pd.DataFrame(subrows)
    S.round(5).to_csv(tab / "phase5_conformal_summary.csv", index=False)
    G.round(5).to_csv(tab / "phase5_conformal_subgroups.csv", index=False)
    pd.DataFrame(qrows).round(5).to_csv(tab / "phase5_quantiles.csv", index=False)

    # paired model comparisons on the same bootstrap resamples (W is shared)
    from itertools import combinations
    drows = []
    for meth in ["marginal", "label_cond", "label_age"]:
        for a, b in combinations(cfg["models"], 2):
            for name, fa, fb in [("ambiguous_macro", stats[(a, meth)]["ambiguous"].mean(1), stats[(b, meth)]["ambiguous"].mean(1)),
                                 ("size_macro", stats[(a, meth)]["size"].mean(1), stats[(b, meth)]["size"].mean(1))]:
                d = fa.astype(float) - fb.astype(float)
                e, lo, hi = cf.weighted_mean_ci(d, W)
                boot = (W @ d) / W.sum(1)
                p = max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / len(boot))
                drows.append({"method": meth, "model_a": a, "model_b": b, "stat": name, "delta": e,
                              "ci_low": lo, "ci_high": hi, "p_two_sided": p})
    D = pd.DataFrame(drows)
    D.round(5).to_csv(tab / "phase5_efficiency_deltas.csv", index=False)
    print("\nPaired ambiguity differences (a - b), label-conditional:")
    for r in D[(D.method == "label_cond") & (D.stat == "ambiguous_macro")].itertuples():
        print(f"  {r.model_a:10s} - {r.model_b:10s} {r.delta:+.4f} [{r.ci_low:+.4f}, {r.ci_high:+.4f}] p={r.p_two_sided:.3f}")

    def get(df, **kw):
        q = df
        for k, v in kw.items():
            q = q[q[k].astype(str) == str(v)]
        r = q.iloc[0]
        return r

    fmt = lambda r: f"{r.estimate:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"
    print(f"calibration (fold 9) group sizes: {cal_sizes}")
    print(f"TEST (fold 10), target coverage {1 - alpha:.0%}")
    for m in cfg["models"]:
        print(f"\n{LABELS[m]}")
        for meth in cfg["methods"]:
            pos = get(S, model=m, method=meth, **{'class': 'HYP'}, stat='coverage_pos').estimate
            print(f"  {meth:13s} HYP|y=1 {pos:.3f} | macro cov {fmt(get(S, model=m, method=meth, **{'class': 'macro'}, stat='coverage'))}"
                  f" | joint cov {fmt(get(S, model=m, method=meth, **{'class': 'joint'}, stat='coverage'))}"
                  f" | ambiguous {get(S, model=m, method=meth, **{'class': 'macro'}, stat='ambiguous').estimate:.3f}"
                  f" | empty {get(S, model=m, method=meth, **{'class': 'macro'}, stat='empty').estimate:.3f}")
        for meth in ["marginal", "mondrian_age", "label_age"]:
            line = []
            for g in dcfg["age_labels"]:
                r = get(G, model=m, method=meth, group_var="age_bin", group=g, **{"class": "macro"}, stat="coverage")
                line.append(f"{g} {r.estimate:.3f}[{r.ci_low:.3f},{r.ci_high:.3f}]")
            print(f"  by age, {meth:13s}: " + "  ".join(line))

    # figures
    set_style()
    order = [("sex", 0, "Male"), ("sex", 1, "Female")] + [("age_bin", a, a.replace(">=", "≥")) for a in dcfg["age_labels"]]
    off = np.linspace(-0.27, 0.27, len(cfg["models"]))

    def panel(ax, stat, method_for, title, cls="macro"):
        for j, m in enumerate(cfg["models"]):
            for i, (var, g, _) in enumerate(order):
                r = get(G, model=m, method=method_for(var), group_var=var, group=g, **{"class": cls}, stat=stat)
                ax.errorbar(i + off[j], r.estimate, yerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]], fmt="o",
                            ms=3.2, color=COLORS[m], elinewidth=1.1, capsize=0, label=LABELS[m] if i == 0 else None)
        ax.axhline(1 - alpha, color="0.35", lw=0.9, ls="--")
        ax.axvline(1.5, color="0.85", lw=0.8)
        ax.set_xticks(range(len(order)), [lab for *_, lab in order], fontsize=6.5)
        ax.set_title(title, fontsize=7.5)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
    panel(axes[0], "coverage", lambda v: "marginal", "Split conformal (one quantile per class)")
    panel(axes[1], "coverage", lambda v: "mondrian_sex" if v == "sex" else "mondrian_age",
          "Mondrian (quantile per group: sex or age)")
    axes[0].set_ylabel("Coverage (mean over classes)")
    axes[0].legend(fontsize=5.5, ncol=2, loc="lower left", frameon=False)
    fig.suptitle(f"Conformal coverage by subgroup on test (target {1 - alpha:.0%}, dashed)", fontsize=8.5, y=1.06)
    savefig(fig, "phase5_subgroup_coverage")

    # coverage of the disease label among positives, per class, by age (marginal vs Mondrian-age)
    pos_methods = ["marginal", "mondrian_age", "label_age"]
    fig, axes = plt.subplots(len(pos_methods), K, figsize=(7.0, 5.0), sharey=True)
    ages = dcfg["age_labels"]
    for r_i, meth in enumerate(pos_methods):
        for k, c in enumerate(C):
            ax = axes[r_i, k]
            for j, m in enumerate(cfg["models"]):
                for i, g in enumerate(ages):
                    r = get(G, model=m, method=meth, group_var="age_bin", group=g, **{"class": c}, stat="coverage_pos")
                    if np.isnan(r.estimate):
                        continue
                    ax.errorbar(i + off[j], r.estimate, yerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]],
                                fmt="o", ms=2.6, color=COLORS[m], elinewidth=0.9, capsize=0,
                                label=LABELS[m] if (i == 0 and k == 0 and r_i == 0) else None)
            ax.axhline(1 - alpha, color="0.35", lw=0.8, ls="--")
            ax.set_xticks(range(len(ages)), [a.replace(">=", "≥") for a in ages], fontsize=5.5)
            if r_i == 0:
                ax.set_title(c, fontsize=8)
            if k == 0:
                ax.set_ylabel(METHOD_LABELS[meth] + "\ncoverage | y=1", fontsize=6.5)
    axes[0, 0].legend(fontsize=5, loc="lower left", frameon=False)
    fig.suptitle("Is the disease label in the set when the disease is present? (test, by age)", fontsize=8.5)
    savefig(fig, "phase5_positive_coverage")

    log_run("conformal", cfg, {f"{r.model}_{r.method}_{r['class']}_{r.stat}": round(r.estimate, 4)
                               for _, r in S[S["class"].isin(["macro", "joint"])].iterrows()}, seed=cfg["seed"])


if __name__ == "__main__":
    main()
