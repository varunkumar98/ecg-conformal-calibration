"""Results payload for the dashboard's analysis views.

Built only from files the experiments already wrote (results/tables/*.csv and the saved
test-fold predictions). Nothing is recomputed except reliability-curve bins, which are a plain
summary of the saved test predictions. Values are rounded to keep the payload small.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "results" / "tables"
P = ROOT / "results" / "predictions"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
MODELS = ["lgbm", "resnet1d", "hubert", "hubert_amp"]
METRIC_FILES = {"lgbm": "phase1_lgbm_metrics", "resnet1d": "phase2_resnet1d_metrics",
                "hubert": "phase3_hubert_metrics", "hubert_amp": "phase3_hubert_amp_metrics"}
R = lambda v, d=4: None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), d)


def _csv(name):
    p = T / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def triple(r, est="estimate"):
    return [R(r[est]), R(r["ci_low"]), R(r["ci_high"])]


def accuracy():
    out = {}
    for m, f in METRIC_FILES.items():
        df = _csv(f)
        if df is not None:
            out[m] = {r.metric: triple(r._asdict()) for r in df.itertuples()}
    return out


def deltas():
    df = _csv("compare_test_auroc_deltas")
    if df is None:
        return []
    return [{"metric": r.metric.replace("delta_", ""), "a": r.model_a, "b": r.model_b, "v": triple(r._asdict()),
             "p": R(r.p_two_sided, 3)} for r in df.itertuples()]


def calibration():
    df = _csv("phase4_calibration")
    out = {}
    if df is not None:
        for r in df.itertuples():
            out.setdefault(r.model, {}).setdefault(r.state, {})[r.metric] = triple(r._asdict())
    temps = _csv("phase4_temperatures")
    T_ = {r["model"]: [R(r[f"T_{c}"], 3) for c in CLASSES] for _, r in temps.iterrows()} if temps is not None else {}
    sg = _csv("phase4_calibration_subgroups")
    groups = []
    if sg is not None:
        for r in sg.itertuples():
            groups.append({"model": r.model, "state": r.state, "var": r.group_var, "group": str(r.group), "n": int(r.n),
                           "ece": [R(r.ece_macro), R(r.ece_macro_ci_low), R(r.ece_macro_ci_high)],
                           "citl": [R(getattr(r, f"citl_{c}")) for c in CLASSES]})
    bc = _csv("phase4_calibration_subgroups_by_class")       # per-class subgroup ECE (scripts/41)
    by_class = {}
    if bc is not None:
        for r in bc.rename(columns={"class": "cls"}).itertuples():
            by_class.setdefault(r.model, {}).setdefault(r.state, {}).setdefault(r.cls, {})[f"{r.group_var}:{r.group}"] = \
                [R(r.ece), R(r.ci_low), R(r.ci_high)]
    return {"metrics": out, "temperatures": T_, "groups": groups, "groups_by_class": by_class}


def reliability(n_bins: int = 10):
    """Equal-width reliability bins from the saved test predictions (raw and temperature-scaled)."""
    out = {}
    for m in MODELS:
        for state, f in [("raw", f"{m}_test.csv"), ("ts", f"{m}_ts_test.csv")]:
            p = P / f
            if not p.exists():
                continue
            df = pd.read_csv(p)
            for c in CLASSES:
                y, z = df[f"y_{c}"].values, df[f"logit_{c}"].values
                pr = 1 / (1 + np.exp(-z))
                b = np.clip((pr * n_bins).astype(int), 0, n_bins - 1)
                pts = [[R(pr[b == k].mean(), 3), R(y[b == k].mean(), 3), int((b == k).sum())]
                       for k in range(n_bins) if (b == k).sum() >= 5]
                out.setdefault(m, {}).setdefault(state, {})[c] = pts
    return out


def conformal():
    s = _csv("phase5_conformal_summary")
    g = _csv("phase5_conformal_subgroups")
    summ, sub = {}, {}
    if s is not None:
        for r in s[s.stat.isin(["coverage", "coverage_pos", "ambiguous", "size", "empty"])].itertuples():
            summ.setdefault(r.model, {}).setdefault(r.method, {}).setdefault(r._3, {})[r.stat] = triple(r._asdict())
    if g is not None:
        g = g[g.stat.isin(["coverage", "coverage_pos", "ambiguous"])]
        for r in g.itertuples():
            sub.setdefault(r.model, {}).setdefault(r.method, {}).setdefault(f"{r.group_var}:{r.group}", {}) \
               .setdefault(r._7, {})[r.stat] = triple(r._asdict())
    eff = _csv("phase5_efficiency_deltas")
    return {"summary": summ, "groups": sub,
            "efficiency": [] if eff is None else eff.round(4).to_dict("records")}


def robustness():
    m = _csv("phase6_corruption_metrics")
    out = {}
    if m is not None:
        for r in m.itertuples():
            out.setdefault(r.model, {}).setdefault(r.setting, {})[r.metric] = triple(r._asdict())
    te = _csv("trust_eval")
    trust = {}
    if te is not None:
        for r in te[te.group == "all"].itertuples():
            trust.setdefault(r.model, {}).setdefault(r.method, {}).setdefault(r.setting, {})[r.metric] = triple(r._asdict())
    audit = _csv("trust_real_noise_audit")
    sqi = _csv("trust_sqi_checks")
    return {"corruption": out, "trust": trust,
            "audit": [] if audit is None else audit[audit.split == "tech_flag"][["model", "group", "n", "metric", "estimate", "ci_low", "ci_high"]].round(4).to_dict("records"),
            "sqi": {} if sqi is None else {r.check: R(r.value, 3) for r in sqi.itertuples()}}


def explain():
    lc = _csv("phase7_lead_contrib")
    ck = _csv("phase7_checks")
    contrib = {}
    if lc is not None:
        for r in lc.itertuples():
            contrib.setdefault(r.model, {}).setdefault(r._2, {})[r.lead] = triple(r._asdict(), "contrib")
    checks = {}
    if ck is not None:
        for r in ck.itertuples():
            key = r.check if pd.isna(r._7) else f"{r.check}:{r._7}"
            checks.setdefault(key, {})[r.model] = R(r.value, 3)
    return {"contrib": contrib, "checks": checks}


def dataset():
    """Split sizes and label counts from the Phase 0 EDA summary."""
    p = T / "eda_summary.json"
    if not p.exists():
        return None
    import json
    e = json.loads(p.read_text())
    return {"records": e["split_sizes"]["records_used"], "patients": e["split_sizes"]["patients_used"],
            "pos": {c: e["class_counts"][c] for c in CLASSES}}


def build():
    return {"classes": CLASSES, "models": MODELS, "dataset": dataset(), "accuracy": accuracy(), "deltas": deltas(),
            "calibration": calibration(), "reliability": reliability(), "conformal": conformal(),
            "robustness": robustness(), "explain": explain()}


def signature() -> tuple:
    files = list(T.glob("*.csv")) + [T / "eda_summary.json"] + [P / f"{m}_{s}test.csv" for m in MODELS for s in ("", "ts_")]
    return tuple(sorted((str(f), f.stat().st_mtime_ns) for f in files if f.exists()))
