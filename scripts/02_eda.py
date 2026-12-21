"""Exploratory data analysis: label distribution, co-occurrence, subgroup counts, example signals.

Usage: uv run python scripts/02_eda.py --config configs/data.yaml
Writes results/tables/eda_*.csv and results/figures/eda_*.{pdf,png}.
Train-fold per-lead amplitude stats are also saved (for later normalization, train only).
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecgcp.data.labels import LEADS
from ecgcp.eval.plotting import (CLASS_COLORS, SEX_COLORS, SPLIT_COLORS, TEXT2,
                                 savefig, set_style)
from ecgcp.utils.common import load_config, resolve, set_seed

SPLITS = ["train", "val", "test"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    cfg = load_config(ap.parse_args().config)
    set_seed(cfg["seed"])
    set_style()
    C, AGE = cfg["classes"], cfg["age_labels"]
    proc, tab = resolve(cfg["processed_dir"]), resolve("results/tables")
    tab.mkdir(parents=True, exist_ok=True)
    meta_all = pd.read_csv(proc / "meta.csv", index_col="ecg_id")
    meta_all["age_bin"] = pd.Categorical(meta_all["age_bin"], AGE, ordered=True)
    X = np.load(proc / "X100_f16.npy", mmap_mode="r")
    m = meta_all[meta_all["use"]]

    # 1. Split sizes and unlabeled records
    sizes = pd.DataFrame({
        "records_all": meta_all.groupby("split").size(),
        "records_unlabeled": meta_all[~meta_all.has_label].groupby("split").size(),
        "records_used": m.groupby("split").size(),
        "patients_used": m.groupby("split").patient_id.nunique(),
    }).reindex(SPLITS)
    sizes.to_csv(tab / "eda_split_sizes.csv")

    # 2. Class counts / prevalence per split
    counts = m.groupby("split")[C].sum().reindex(SPLITS)
    prev = m.groupby("split")[C].mean().reindex(SPLITS)
    out = pd.concat({"n_pos": counts, "prevalence": prev.round(4)}, axis=1)
    out.to_csv(tab / "eda_class_prevalence.csv")

    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    w = 0.26
    for k, s in enumerate(SPLITS):
        ax.bar(np.arange(len(C)) + (k - 1) * w, prev.loc[s], w * 0.92,
               color=SPLIT_COLORS[s], label=f"{s} (n={sizes.loc[s, 'records_used']:,})")
    ax.set_xticks(range(len(C)), C)
    ax.set_ylabel("Prevalence")
    ax.legend(loc="upper right")
    ax.set_title("Superclass prevalence by split")
    savefig(fig, "eda_class_prevalence")

    # 3. Label cardinality and co-occurrence (train)
    tr = m[m.split == "train"]
    card = m.groupby("split").n_labels.value_counts().unstack(fill_value=0).reindex(SPLITS)
    card.to_csv(tab / "eda_label_cardinality.csv")
    Y = tr[C].values
    co = (Y.T @ Y) / Y.sum(0)[:, None]          # P(col | row)
    pd.DataFrame(co, C, C).round(3).to_csv(tab / "eda_cooccurrence_train.csv")
    fig, ax = plt.subplots(figsize=(2.8, 2.4))
    im = ax.imshow(co, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(5), C)
    ax.set_yticks(range(5), C)
    ax.grid(False)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{co[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if co[i, j] > 0.6 else "#191919")
    ax.set_xlabel("P(column | row)")
    ax.set_title("Label co-occurrence (train)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    savefig(fig, "eda_cooccurrence")

    # 4. Subgroup counts: split x sex, split x age bin, and positives per class/subgroup
    sub_sex = pd.crosstab(m.split, m.sex_str).reindex(SPLITS)
    sub_age = pd.crosstab(m.split, m.age_bin).reindex(SPLITS)
    pd.concat({"sex": sub_sex, "age_bin": sub_age}, axis=1).to_csv(tab / "eda_subgroup_counts.csv")
    rows = []
    for s in ["val", "test"]:
        ms = m[m.split == s]
        for gname, gcol in [("sex", "sex_str"), ("age_bin", "age_bin")]:
            for g, mg in ms.groupby(gcol, observed=True):
                rows.append({"split": s, "group_type": gname, "group": g, "n": len(mg),
                             **{f"pos_{c}": int(mg[c].sum()) for c in C}})
    pos = pd.DataFrame(rows)
    pos.to_csv(tab / "eda_subgroup_positives_val_test.csv", index=False)

    # Prevalence by subgroup (all used records)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3), sharey=True)
    pv_sex = m.groupby("sex_str")[C].mean().reindex(["male", "female"])
    for k, g in enumerate(pv_sex.index):
        axes[0].bar(np.arange(5) + (k - 0.5) * 0.38, pv_sex.loc[g], 0.36,
                    color=SEX_COLORS[g], label=f"{g} (n={(m.sex_str == g).sum():,})")
    axes[0].set_xticks(range(5), C)
    axes[0].set_ylabel("Prevalence")
    axes[0].legend()
    axes[0].set_title("By sex")
    pv_age = m.groupby("age_bin", observed=True)[C].mean()
    shades = ["#bcd7f5", "#7fb2ec", "#257de0", "#164b87"]   # one-hue sequential ramp
    for k, g in enumerate(pv_age.index):
        axes[1].bar(np.arange(5) + (k - 1.5) * 0.2, pv_age.loc[g], 0.19, color=shades[k],
                    label=f"{g} (n={(m.age_bin == g).sum():,})")
    axes[1].set_xticks(range(5), C)
    axes[1].legend(title="Age", title_fontsize=7)
    axes[1].set_title("By age bin")
    savefig(fig, "eda_prevalence_by_subgroup")

    # Age distribution
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    bins = np.arange(0, 96, 5)
    for g in ["male", "female"]:
        ax.hist(m.loc[m.sex_str == g, "age"], bins=bins, histtype="step", lw=1.5,
                color=SEX_COLORS[g], label=g)
    for b in cfg["age_bins"][1:-1]:
        ax.axvline(b, color=TEXT2, lw=0.6, ls="--")
    ax.set_xlabel("Age (years; >89 recoded to 90)")
    ax.set_ylabel("Records")
    ax.legend()
    ax.set_title("Age distribution")
    savefig(fig, "eda_age_distribution")

    # 5. Signal quality flags per split (relevant to RQ4)
    qcols = [c for c in m.columns if c.startswith("q_")]
    q = m.groupby("split")[qcols].mean().reindex(SPLITS).round(4)
    q.to_csv(tab / "eda_signal_quality_flags.csv")

    # 6. Example signals: one single-label train record per class
    rng = np.random.default_rng(cfg["seed"])
    fig, axes = plt.subplots(12, 5, figsize=(7.0, 7.5), sharex=True)
    t = np.arange(cfg["n_samples"]) / cfg["sampling_rate"]
    for j, c in enumerate(C):
        cand = tr[(tr[c] == 1) & (tr.n_labels == 1) & tr.validated_by_human]
        r = cand.iloc[rng.integers(len(cand))]
        sig = X[int(r.row)].astype(np.float32)
        for i in range(12):
            ax = axes[i, j]
            ax.plot(t, sig[i], color=CLASS_COLORS[c], lw=0.6)
            ax.set_yticks([])
            ax.grid(False)
            ax.spines["left"].set_visible(False)
            if j == 0:
                ax.set_ylabel(LEADS[i], rotation=0, ha="right", va="center", fontsize=6.5)
        axes[0, j].set_title(f"{c}\n#{r.name} · {r.sex_str[0].upper()} · {int(r.age)} y", fontsize=7)
    for j in range(5):
        axes[-1, j].set_xlabel("Time (s)")
    fig.subplots_adjust(hspace=0.05, wspace=0.08)
    savefig(fig, "eda_example_signals")

    # 7. Per-lead amplitude stats, TRAIN ONLY, chunked over the memmap
    idx = np.sort(tr.row.values)
    s1, s2, n = np.zeros(12), np.zeros(12), 0
    amp_max = np.zeros(len(idx))
    for k in range(0, len(idx), 1024):
        xb = X[idx[k:k + 1024]].astype(np.float32)
        s1 += xb.sum((0, 2))
        s2 += (xb.astype(np.float64) ** 2).sum((0, 2))
        n += xb.shape[0] * xb.shape[2]
        amp_max[k:k + 1024] = np.abs(xb).max((1, 2))
    mu = s1 / n
    sd = np.sqrt(s2 / n - mu ** 2)
    stats = pd.DataFrame({"lead": LEADS, "mean_mV": mu, "std_mV": sd})
    stats.to_csv(tab / "eda_train_lead_stats.csv", index=False)
    np.savez(proc / "train_lead_stats.npz", mean=mu, std=sd)

    summary = {
        "split_sizes": sizes.to_dict(), "class_counts": counts.to_dict(),
        "train_abs_amp_percentiles_mV": dict(zip(["p50", "p99", "p99.9", "max"],
            np.percentile(amp_max, [50, 99, 99.9, 100]).round(2).tolist())),
        "age_recoded_from_300": int(meta_all.age_recoded.sum()),
        "age_missing": int(meta_all.age.isna().sum()),
        "smallest_val_group_pos": pos[pos.split == "val"].set_index(["group"])[
            [f"pos_{c}" for c in C]].min().to_dict(),
    }
    with open(tab / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(sizes, out, sub_sex, sub_age, card, q, stats.round(3), sep="\n\n")
    print(pos.to_string())
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
