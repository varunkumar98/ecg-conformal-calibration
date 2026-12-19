"""Phase 7c: what the attributions say, and whether to trust them.

Usage: uv run python scripts/72_saliency_eval.py
Inputs: data/processed/attr/{pairs.csv, resnet1d_ig.npz, resnet1d_random_ig.npz, hubert_ig.npz, lgbm_shap.npz}

Primary measure: the *signed* contribution of each lead to the class logit (IG summed over time;
TreeSHAP summed over that lead's features), in logit units for all three models. Unsigned |IG|
maps are kept only as a documented failure: they track input amplitude and pass for a
random-weight network too (model-randomization test, Adebayo et al. 2018).
Outputs:
  results/tables/phase7_lead_contrib.csv    model x class x lead mean signed contribution (bootstrap CI over records)
  results/tables/phase7_checks.csv          completeness, deletion faithfulness, randomization, agreement
  results/tables/phase7_beat.csv            net signed contribution in the QRS and ST-T windows
  results/figures/phase7_lead_contrib.{pdf,png}
  results/figures/phase7_beat_profiles.{pdf,png}
  results/figures/phase7_example.{pdf,png}
"""
import matplotlib.pyplot as plt
import neurokit2 as nk
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from ecgcp.data.labels import LEADS
from ecgcp.data.memmap import open_signals
from ecgcp.eval import attribution as at
from ecgcp.eval.plotting import PALETTE, savefig, set_style
from ecgcp.utils.common import load_config, resolve

LBL = {"lgbm": "LightGBM (TreeSHAP)", "resnet1d": "xResNet1d (IG)", "hubert": "HuBERT-ECG probe (IG)",
       "resnet1d_random": "xResNet1d, random weights (IG)"}
COL = {"lgbm": PALETTE[6], "resnet1d": PALETTE[5], "hubert": PALETTE[7], "resnet1d_random": "0.55"}
LEADS_D = [l.replace("AV", "aV") for l in LEADS]


def boot_ci(x, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return np.quantile(b, [0.025, 0.975], axis=0)


def rho_rows(a, b):
    return np.array([spearmanr(x, y)[0] for x, y in zip(a, b)])


def summarize(name, model, r, checks):
    lo, hi = boot_ci(r[~np.isnan(r)])
    checks.append({"check": name, "model": model, "value": np.nanmedian(r), "mean": np.nanmean(r), "ci_low": lo, "ci_high": hi})
    return f"median {np.nanmedian(r):+.2f} (mean {np.nanmean(r):+.2f} [{lo:+.2f}, {hi:+.2f}])"


def main():
    cfg = load_config("configs/saliency.yaml")
    C = load_config(cfg["data_config"])["classes"]
    fs = cfg["fs"]
    d = resolve(cfg["out_dir"])
    pairs = pd.read_csv(d / "pairs.csv")
    cls = pairs.class_idx.values
    ig = {m: np.load(d / f"{m}_ig.npz") for m in ["resnet1d", "resnet1d_random", "hubert"]}
    A = {m: ig[m]["attr"].astype(np.float32) for m in ig}
    sh = np.load(d / "lgbm_shap.npz")
    Cn = {m: at.lead_contributions(A[m]) for m in A}
    Cn["lgbm"], lgbm_global = at.shap_lead_contributions(sh["contrib"], list(sh["names"]), LEADS)
    models = ["lgbm", "resnet1d", "hubert"]
    checks = []

    # 1. class-level signed lead contributions
    rows = []
    for m in models + ["resnet1d_random"]:
        for k, c in enumerate(C):
            v = Cn[m][cls == k]
            lo, hi = boot_ci(v)
            rows += [{"model": m, "class": c, "lead": l, "contrib": v[:, j].mean(), "ci_low": lo[j], "ci_high": hi[j]}
                     for j, l in enumerate(LEADS_D)]
            if m == "lgbm":
                g = lgbm_global[cls == k]; glo, ghi = boot_ci(g)
                rows.append({"model": m, "class": c, "lead": "lead-agnostic", "contrib": g.mean(), "ci_low": glo, "ci_high": ghi})
    LC = pd.DataFrame(rows)
    LC.round(4).to_csv(resolve("results/tables/phase7_lead_contrib.csv"), index=False)

    # 2. completeness
    print("IG completeness |sum(attr) - (f(x) - f(0))| in logits:")
    for m in ["resnet1d", "hubert"]:
        g = ig[m]["gap"]; rel = g[:, 0] / np.maximum(g[:, 1], 1)
        steps = ig[m]["steps"] if "steps" in ig[m] else None
        print(f"  {m:9s} median {np.median(g[:, 0]):.3f}, max {g[:, 0].max():.3f}; >5% of max(span,1): {(rel > 0.05).sum()} pairs"
              + (f"; steps used {dict(zip(*np.unique(steps, return_counts=True)))}" if steps is not None else ""))
        checks += [{"check": "ig_abs_error_median", "model": m, "value": np.median(g[:, 0])},
                   {"check": "ig_abs_error_max", "model": m, "value": g[:, 0].max()},
                   {"check": "ig_rel_error_gt_5pct_pairs", "model": m, "value": int((rel > 0.05).sum())},
                   {"check": "ig_span_median", "model": m, "value": np.median(g[:, 1])}]

    # 3. deletion faithfulness: does a lead's attributed contribution predict the logit change when it is zeroed?
    print("deletion faithfulness (per-record Spearman over 12 leads, attribution vs logit drop when the lead is zeroed):")
    for m in ["resnet1d", "hubert"]:
        drop = ig[m]["logit"][:, None] - ig[m]["deletion_logits"]
        s_signed = summarize("deletion_spearman_signed", m, rho_rows(Cn[m], drop), checks)
        s_abs = summarize("deletion_spearman_unsigned", m, rho_rows(np.abs(A[m]).sum(-1), drop), checks)
        i = np.arange(len(drop))
        top, bot, avg = drop[i, Cn[m].argmax(1)], drop[i, Cn[m].argmin(1)], drop.mean(1)
        p = wilcoxon(top, avg).pvalue
        checks += [{"check": "deletion_drop_at_max_contrib_lead_median", "model": m, "value": np.median(top)},
                   {"check": "deletion_drop_at_min_contrib_lead_median", "model": m, "value": np.median(bot)},
                   {"check": "deletion_drop_average_lead_median", "model": m, "value": np.median(avg)},
                   {"check": "deletion_max_vs_average_wilcoxon_p", "model": m, "value": p}]
        print(f"  {m:9s} signed: {s_signed}; unsigned: {s_abs}\n"
              f"            zeroing the most-positive lead drops the logit {np.median(top):+.3f} (median), "
              f"most-negative {np.median(bot):+.3f}, average lead {np.median(avg):+.3f}; max vs average p={p:.1e}")

    # 4. model randomization: trained vs random-weight ResNet (should differ if the map reflects learned weights)
    bins = lambda a: a.reshape(len(a), 12, 100, 10).sum(-1).reshape(len(a), -1)            # 0.1 s bins
    print("model randomization, Spearman trained vs random-weight ResNet (low = passes):")
    for name, a, b in [("unsigned lead shares", np.abs(A["resnet1d"]).sum(-1), np.abs(A["resnet1d_random"]).sum(-1)),
                       ("unsigned lead x 0.1 s map", bins(np.abs(A["resnet1d"])), bins(np.abs(A["resnet1d_random"]))),
                       ("signed lead contributions", Cn["resnet1d"], Cn["resnet1d_random"]),
                       ("signed lead x 0.1 s map", bins(A["resnet1d"]), bins(A["resnet1d_random"]))]:
        print(f"  {name:26s} {summarize('randomization_' + name.replace(' ', '_'), 'resnet1d', rho_rows(a, b), checks)}")
    z = (np.asarray([open_signals(resolve(cfg['signals_path']))[r] for r in pairs.row], np.float32))
    st = np.load(resolve("data/processed/train_lead_stats.npz"))
    mag = np.abs((z - st["mean"][:, None]) / st["std"][:, None]).sum(-1)
    for m in ["resnet1d", "resnet1d_random", "hubert"]:
        print(f"  |IG| per lead vs |standardized input| per lead, {m:15s} "
              f"{summarize('unsigned_vs_input_magnitude', m, rho_rows(np.abs(A[m]).sum(-1), mag), checks)}")

    # 4b. where in the signal the evidence sits: share of |IG| on each lead's flattest half of samples
    # (|x - lead median| below that lead's median deviation); 0.5 = amplitude-independent
    dev_ = np.abs(z - np.median(z, -1, keepdims=True))
    flat = dev_ < np.median(dev_, -1, keepdims=True)
    print("share of |IG| on the flattest half of each lead's samples (0.5 = amplitude-blind):")
    for m in ["resnet1d", "resnet1d_random", "hubert"]:
        a = np.abs(A[m]); r = (a * flat).sum((1, 2)) / a.sum((1, 2))
        print(f"  {m:16s} {summarize('flat_half_share', m, r, checks)}")

    # 5. agreement between models on class-mean signed lead contributions
    print("agreement of class-mean signed lead contributions (Spearman over 12 leads):")
    for k, c in enumerate(C):
        v = {m: Cn[m][cls == k].mean(0) for m in models}
        r = {f"{a}~{b}": spearmanr(v[a], v[b])[0] for a, b in [("lgbm", "resnet1d"), ("lgbm", "hubert"), ("resnet1d", "hubert")]}
        print(f"  {c:5s} " + "  ".join(f"{key} {val:+.2f}" for key, val in r.items()))
        checks += [{"check": "agreement_class_mean_signed", "model": key, "class": c, "value": val} for key, val in r.items()]

    # 6. beat-aligned signed contributions (R peaks on clean lead II)
    X = open_signals(resolve(cfg["signals_path"]))
    pre, post = int(cfg["beat"]["pre_s"] * fs), int(cfg["beat"]["post_s"] * fs)
    rpk, beats = [], []
    for r in pairs.row.values:
        sig = np.asarray(X[r, 1], np.float64)
        try:
            p = np.asarray(nk.ecg_peaks(nk.ecg_clean(sig, sampling_rate=fs), sampling_rate=fs)[1]["ECG_R_Peaks"], int)
        except Exception:
            p = np.array([], int)
        rpk.append(p)
        ok = p[(p - pre >= 0) & (p + post <= sig.size)]
        beats.append(np.mean([sig[k - pre:k + post] for k in ok], 0) if len(ok) else np.full(pre + post, np.nan))
    beats = np.array(beats)
    t = np.arange(-pre, post) / fs
    win = {"qrs": (t >= cfg["beat"]["qrs_s"][0]) & (t < cfg["beat"]["qrs_s"][1]),
           "stt": (t >= cfg["beat"]["stt_s"][0]) & (t < cfg["beat"]["stt_s"][1])}
    prof = {m: at.beat_profile(A[m], rpk, pre, post, signed=True, normalize=False) for m in ["resnet1d", "resnet1d_random", "hubert"]}
    brow = []
    print("net signed contribution per beat (logits) in QRS (+-60 ms) | ST-T (100-450 ms):")
    for m in prof:
        line = []
        for k, c in enumerate(C):
            P = prof[m][cls == k]; P = P[~np.isnan(P).any(1)]
            q, s_ = P[:, win["qrs"]].sum(1), P[:, win["stt"]].sum(1)
            (qlo, qhi), (slo, shi) = boot_ci(q), boot_ci(s_)
            brow.append({"model": m, "class": c, "n": len(P), "qrs": q.mean(), "qrs_ci_low": qlo, "qrs_ci_high": qhi,
                         "stt": s_.mean(), "stt_ci_low": slo, "stt_ci_high": shi})
            line.append(f"{c} {q.mean():+.2f}|{s_.mean():+.2f}")
        print(f"  {m:16s} " + "  ".join(line))
    pd.DataFrame(brow).round(4).to_csv(resolve("results/tables/phase7_beat.csv"), index=False)
    checks.append({"check": "records_with_rpeaks", "model": "all", "value": float(np.mean([len(p) > 0 for p in rpk]))})
    pd.DataFrame(checks).round(5).to_csv(resolve("results/tables/phase7_checks.csv"), index=False)

    # figures
    set_style()
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.6))
    fig.subplots_adjust(hspace=0.45)
    for ax, m in zip(axes, models):
        M = np.array([LC[(LC.model == m) & (LC["class"] == c) & (LC.lead != "lead-agnostic")].contrib.values for c in C])
        v = np.abs(M).max()
        ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                ax.text(j, i, f"{M[i, j]:+.1f}".replace("+0.", "+.").replace("-0.", "-."), ha="center", va="center",
                        fontsize=6, color="white" if abs(M[i, j]) > 0.6 * v else "0.2")
        ax.set_xticks(range(12), LEADS_D, fontsize=6.5)
        ax.set_yticks(range(len(C)), C, fontsize=6.5)
        ax.set_title(LBL[m], fontsize=7.5)
        ax.grid(False)
    g = [LC[(LC.model == "lgbm") & (LC["class"] == c) & (LC.lead == "lead-agnostic")].contrib.iloc[0] for c in C]
    fig.suptitle("Mean signed contribution of each lead to the true class's logit (red = evidence for the class)\n"
                 f"logit units, colour scale per model; LightGBM's lead-agnostic features add {min(g):+.1f} to {max(g):+.1f}",
                 fontsize=7.5, y=0.97)
    savefig(fig, "phase7_lead_contrib")

    fig, axes = plt.subplots(2, len(C), figsize=(7.0, 3.4), sharex=True)
    fig.subplots_adjust(hspace=0.35, wspace=0.3)
    for row, ms in enumerate([["resnet1d", "resnet1d_random"], ["hubert"]]):
        for k, c in enumerate(C):
            ax, sel = axes[row, k], cls == k
            ax.axvspan(*np.array(cfg["beat"]["qrs_s"]) * 1000, color="0.92", zorder=0, lw=0)
            ax.axhline(0, color="0.6", lw=0.5)
            for m in ms:
                ax.plot(t * 1000, np.nanmean(prof[m][sel], 0), color=COL[m], lw=1.2 if m != "resnet1d_random" else 0.9,
                        ls="-" if m != "resnet1d_random" else "--", label=LBL[m].replace(" (IG)", ""))
            ax2 = ax.twinx(); ax2.plot(t * 1000, np.nanmean(beats[sel], 0), color="0.75", lw=0.7, zorder=0)
            ax2.set_yticks([]); ax2.grid(False)
            for s_ in ax2.spines.values():
                s_.set_visible(False)
            ax.tick_params(labelsize=5.5)
            if row == 0:
                ax.set_title(c, fontsize=7.5)
            else:
                ax.set_xlabel("ms from R", fontsize=6.5)
        axes[row, 0].set_ylabel("logit per sample", fontsize=6.5)
    h = [axes[0, 0].get_legend_handles_labels(), axes[1, 0].get_legend_handles_labels()]
    fig.legend(h[0][0] + h[1][0], h[0][1] + h[1][1], fontsize=6, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("Beat-aligned signed attribution to the true class (grey: mean lead-II beat; shaded: QRS window)",
                 fontsize=7.5, y=1.03)
    savefig(fig, "phase7_beat_profiles")

    # example: HYP pair both models call positive, median ResNet logit among those (rule fixed in advance)
    k = C.index("HYP")
    cand = np.flatnonzero((cls == k) & (ig["resnet1d"]["logit"] > 0) & (ig["hubert"]["logit"] > 0))
    i = cand[np.argsort(ig["resnet1d"]["logit"][cand])[len(cand) // 2]]
    x = np.asarray(X[pairs.row.values[i]], np.float32)
    tt = np.arange(x.shape[1]) / fs
    sm = lambda a: np.convolve(a, np.ones(5) / 5, mode="same")
    fig, axes = plt.subplots(12, 2, figsize=(7.0, 6.2), sharex=True)
    for col, m in enumerate(["resnet1d", "hubert"]):
        a = np.stack([sm(r) for r in A[m][i]]); v = np.abs(a).max()
        for j in range(12):
            ax = axes[j, col]
            ax.imshow(a[j][None], cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto",
                      extent=(0, tt[-1], x[j].min() - 0.1, x[j].max() + 0.1))
            ax.plot(tt, x[j], color="0.1", lw=0.5)
            ax.set_yticks([]); ax.grid(False)
            ax.set_ylabel(f"{LEADS_D[j]} {Cn[m][i, j]:+.2f}", fontsize=5, rotation=0, ha="right", va="center")
            for s_ in ax.spines.values():
                s_.set_visible(False)
            if j < 11:
                ax.tick_params(bottom=False)
        axes[0, col].set_title(f"{LBL[m]}; HYP logit {ig[m]['logit'][i]:+.2f}", fontsize=7)
        axes[-1, col].set_xlabel("s", fontsize=6.5)
    fig.suptitle(f"Example HYP record (test ecg_id {pairs.ecg_id.values[i]}); red/blue = evidence for/against HYP; "
                 "label = lead's total contribution", fontsize=7.5, y=0.93)
    savefig(fig, "phase7_example")


if __name__ == "__main__":
    main()
