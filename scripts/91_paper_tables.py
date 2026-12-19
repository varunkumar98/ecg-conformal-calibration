"""Phase 8: the four paper tables, condensed from results/tables/*.csv (no recomputation).

Writes paper/tables/table{1..4}.tex (booktabs) and paper/tables/tables.md (same content).
  T1  discrimination and calibration (RQ1, RQ2)
  T2  conformal coverage: overall, oldest patients, present diseases (RQ3)
  T3  robustness and the trust layer (RQ4, Phase 7b)
  T4  attribution sanity checks (Phase 7)
All intervals are 95% patient-level bootstrap CIs (1,000 resamples) on the test fold.
"""
from __future__ import annotations

import pandas as pd

from ecgcp.utils.common import resolve

T = resolve("results/tables")
OUT = resolve("paper/tables")
MODELS = ["lgbm", "resnet1d", "hubert", "hubert_amp"]
NAME = {"lgbm": "LightGBM (features)", "resnet1d": "xResNet1d (scratch)", "hubert": "HuBERT-ECG probe",
        "hubert_amp": "HuBERT-ECG + amp."}
METRIC_FILE = {"lgbm": "phase1_lgbm_metrics", "resnet1d": "phase2_resnet1d_metrics",
               "hubert": "phase3_hubert_metrics", "hubert_amp": "phase3_hubert_amp_metrics"}


def ci(r, d=3, pct=False):
    k = 100 if pct else 1
    dd = 1 if pct else d
    return (f"{k * r['estimate']:.{dd}f}", f"[{k * r['ci_low']:.{dd}f}, {k * r['ci_high']:.{dd}f}]")


def emit(name, caption, cols, rows, notes):
    """rows: list of (label, [(value, ci_or_None), ...])"""
    md = [f"**{caption}**", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for lab, cells in rows:
        md.append("| " + " | ".join([lab] + [v if c is None else f"{v} {c}" for v, c in cells]) + " |")
    md += ["", f"*{notes}*", ""]
    tex = [r"\begin{table*}[t]", r"\centering\small", rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}",
           r"\begin{tabular}{l" + "c" * (len(cols) - 1) + "}", r"\toprule",
           " & ".join(c.replace("%", r"\%").replace("≥", r"$\geq$").replace("→", r"$\to$") for c in cols) + r" \\", r"\midrule"]
    for lab, cells in rows:
        tex.append(" & ".join([lab] + [v if c is None else rf"{v}\,{{\tiny {c}}}" for v, c in cells]).replace("%", r"\%") + r" \\")
    note_tex = notes.replace("%", r"\%").replace("≥", r"$\geq$")
    tex += [r"\bottomrule", r"\end{tabular}", rf"\par\vspace{{2pt}}{{\footnotesize {note_tex}}}", r"\end{table*}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(tex))
    return "\n".join(md)


def table1():
    cal = pd.read_csv(T / "phase4_calibration.csv").set_index(["model", "state", "metric"])
    temps = pd.read_csv(T / "phase4_temperatures.csv", index_col="model")
    rows = []
    for m in MODELS:
        acc = pd.read_csv(T / f"{METRIC_FILE[m]}.csv", index_col="metric")
        tt = temps.loc[m].values
        rows.append((NAME[m], [ci(acc.loc["auroc_macro"]), ci(acc.loc["auprc_macro"]),
                               ci(cal.loc[(m, "raw", "ece_macro")]), ci(cal.loc[(m, "ts", "ece_macro")]),
                               ci(cal.loc[(m, "ts", "brier_macro")]), (f"{tt.min():.2f}–{tt.max():.2f}", None)]))
    return emit("table1", "Discrimination and calibration on the held-out test fold (n = 2,158 ECGs).",
                ["Model", "Macro AUROC", "Macro AUPRC", "ECE raw", "ECE after TS", "Brier after TS", "Temperatures"], rows,
                "ECE: macro expected calibration error, bias-corrected. TS: per-class temperature scaling fit on fold 9.")


def table2():
    s = pd.read_csv(T / "phase5_conformal_summary.csv").set_index(["model", "method", "class", "stat"])
    g = pd.read_csv(T / "phase5_conformal_subgroups.csv")
    g = g[(g.group_var == "age_bin") & (g.group == ">=75") & (g["class"] == "macro") & (g.stat == "coverage")].set_index(["model", "method"])
    rows = []
    for m in MODELS:
        rows.append((NAME[m], [ci(s.loc[(m, "marginal", "macro", "coverage")], pct=True),
                               ci(g.loc[(m, "marginal")], pct=True), ci(g.loc[(m, "mondrian_age")], pct=True),
                               ci(s.loc[(m, "marginal", "HYP", "coverage_pos")], pct=True),
                               ci(s.loc[(m, "label_cond", "HYP", "coverage_pos")], pct=True),
                               ci(s.loc[(m, "label_cond", "macro", "ambiguous")], pct=True)]))
    return emit("table2", "Conformal prediction at a 90% target (alpha = 0.1), calibrated on fold 9.",
                ["Model", "Coverage, all", "Age ≥75, single threshold", "Age ≥75, per age band",
                 "HYP caught, single", "HYP caught, label-cond.", "Unsure, label-cond."], rows,
                "Coverage: share of per-class answers containing the true label. HYP caught: coverage among patients with hypertrophy "
                "(the class where a single threshold fails most). Unsure: share of answers keeping both labels. All values in %.")


def table3():
    c = pd.read_csv(T / "phase6_corruption_metrics.csv").set_index(["model", "setting", "metric"])
    te = pd.read_csv(T / "trust_eval.csv")
    te = te[te.group == "all"].set_index(["model", "setting", "method", "metric"])
    dl = pd.read_csv(T / "trust_eval_deltas.csv")
    dl = dl[dl.group == "all"].set_index(["model", "setting", "metric"])
    zero = [x for x in c.index.get_level_values("setting").unique() if x.startswith("zero_")]
    rows = []
    for m in MODELS:
        worst = min(zero, key=lambda z: c.loc[(m, z, "auroc_macro"), "estimate"])
        d = dl.loc[(m, "noise_snr0", "disease_coverage")]
        rows.append((NAME[m], [ci(c.loc[(m, "clean", "auroc_macro")]), ci(c.loc[(m, "noise_snr0", "auroc_macro")]),
                               ci(c.loc[(m, "wander_1mV", "auroc_macro")]),
                               (f"{c.loc[(m, worst, 'auroc_macro'), 'estimate']:.3f} ({worst[5:].replace('AV', 'aV')})", None),
                               ci(te.loc[(m, "noise_snr0", "baseline", "disease_coverage")], pct=True),
                               ci(te.loc[(m, "noise_snr0", "qa+guard", "disease_coverage")], pct=True),
                               (f"{100 * d.delta:+.1f}", f"[{100 * d.ci_low:+.1f}, {100 * d.ci_high:+.1f}]")]))
    flat = te.xs("qa+guard", level="method").xs("abstain", level="metric")["estimate"]
    zero_rate = flat[flat.index.get_level_values("setting").str.startswith("zero_")].min()
    clean_rate = flat.xs("clean", level="setting").max()
    return emit("table3", "Robustness to test-time corruption, and the signal-quality-aware trust layer.",
                ["Model", "AUROC clean", "AUROC 0 dB noise", "AUROC wander 1 mV", "AUROC worst flat lead",
                 "Disease cov. 0 dB, standard", "Disease cov. 0 dB, trust layer", "Change (pts)"], rows,
                f"Corruptions applied to the test fold only; models, temperatures and thresholds unchanged. Standard: label-conditional "
                f"conformal on fold 9. Trust layer: thresholds per signal-quality band, calibrated on fold 9 plus noisy copies. Its "
                f"flat-lead guard requests a re-recording for {100 * zero_rate:.0f}% of flat-lead ECGs and {100 * clean_rate:.0f}% of clean ones.")


def table4():
    k = pd.read_csv(T / "phase7_checks.csv")
    k = k[k["class"].isna()].set_index(["check", "model"])

    def val(check, m, d=2):
        if (check, m) not in k.index:
            return ("–", None)
        r = k.loc[(check, m)]
        if pd.notna(r.get("ci_low")):                      # CI is for the mean over pairs
            return (f"{r['mean']:.{d}f}", f"[{r['ci_low']:.{d}f}, {r['ci_high']:.{d}f}]")
        return (f"{r['value']:.{d}f}", None)

    rows = []
    for m in ["resnet1d", "hubert"]:
        rows.append((NAME[m], [val("ig_abs_error_max", m), val("deletion_spearman_signed", m), val("deletion_spearman_unsigned", m),
                               val("randomization_signed_lead_contributions", m), val("randomization_unsigned_lead_shares", m),
                               val("flat_half_share", m)]))
    return emit("table4", "Sanity checks for Integrated Gradients lead attributions (200 test ECG-class pairs).",
                ["Model", "Max completeness error (logit)", "Deletion ρ, signed", "Deletion ρ, unsigned",
                 "Randomization ρ, signed", "Randomization ρ, unsigned", "Share on flattest half"], rows,
                "Deletion: Spearman correlation between a lead's attribution and the logit drop when it is flattened (higher = faithful). "
                "Randomization: correlation with the same map from a random-weight network (lower = passes; run for xResNet1d). "
                "HuBERT completeness error is within 5% of each pair's score span after refinement. LightGBM uses exact TreeSHAP.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    md = "\n".join(["# Paper tables", "", "Generated by `scripts/91_paper_tables.py` from `results/tables/`. 95% patient-bootstrap CIs in brackets.", "",
                    table1(), table2(), table3(), table4()])
    (OUT / "tables.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
