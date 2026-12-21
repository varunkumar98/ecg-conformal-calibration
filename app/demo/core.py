"""Demo logic, independent of the UI. Reads only cached outputs; runs no model.

  data/processed/demo/cache.npz            scripts/90_demo_cache.py
  data/processed/corrupted/<setting>.npy   the exact test signals each model saw (scripts/60)
  data/processed/attr/*                    signed attributions for 197 test ECGs (scripts/70-71)

A hosted copy may ship a subset of signals instead of data/processed/corrupted (scripts/92_space_bundle.py):
  data/processed/demo/signals/ids.npy + <setting>.npy   the same arrays, restricted to those ECG ids
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CLASS_NAMES = {"NORM": "Normal ECG", "MI": "Myocardial infarction", "STTC": "ST/T change",
               "CD": "Conduction disturbance", "HYP": "Hypertrophy"}
MODEL_NAMES = {"lgbm": "LightGBM (ECG features)", "resnet1d": "xResNet1d (trained from scratch)",
               "hubert": "HuBERT-ECG (frozen) + linear probe", "hubert_amp": "HuBERT-ECG + amplitude features"}
ANSWERS = {0: "absent", 1: "present", 2: "unsure", 3: "no answer"}


def setting_label(s: str) -> str:
    if s == "clean":
        return "Clean recording"
    if s.startswith("noise_snr"):
        return f"Electrical noise, {s[9:]} dB SNR"
    if s.startswith("wander_"):
        return f"Baseline wander, {s[7:]}"
    return f"Lead {s[5:].replace('AV', 'aV')} disconnected (flat)"


def select_subset(ecg_ids: np.ndarray, Y: np.ndarray, explained: list[int], n: int = 300, seed: int = 0) -> np.ndarray:
    """Positions of the ECGs a hosted copy ships: every explained ECG plus a class-stratified random sample of the rest
    (stratum = the rarest positive label, so every class appears), sorted by position in the test fold."""
    rng = np.random.default_rng(seed)
    ex = set(int(e) for e in explained)
    rest = np.array([i for i, e in enumerate(ecg_ids) if int(e) not in ex])
    k = max(0, n - len(ex))
    order = np.argsort(Y.sum(0))
    strata = np.array([next((c for c in order if Y[i, c]), -1) for i in rest])
    pick = []
    for st in np.unique(strata):
        m = rest[strata == st]
        pick += list(rng.choice(m, size=min(len(m), round(k * len(m) / len(rest))), replace=False))
    return np.array(sorted([int(np.where(ecg_ids == e)[0][0]) for e in ex] + [int(i) for i in pick]))


@dataclass
class View:
    signal: np.ndarray            # (12, T) mV, as the model saw it
    probs: np.ndarray             # (5,) temperature-scaled
    answers: np.ndarray           # (5,) codes, from the chosen predictor
    truth: np.ndarray             # (5,) 0/1
    rerecord: bool
    quality: float                # higher = worse
    quality_bin: int              # 1 (best) .. n_bins (worst)
    n_bins: int
    flat_leads: list[str]
    attribution: np.ndarray | None   # (12, T) signed, or None
    lead_contrib: np.ndarray | None  # (12,) signed logit contribution, or None
    explained_class: str | None


class Demo:
    def __init__(self, root: Path = ROOT):
        z = np.load(root / "data/processed/demo/cache.npz", allow_pickle=False)
        self.z = {k: z[k] for k in z.files}
        self.classes = list(self.z["classes"])
        self.models = list(self.z["models"])
        self.settings = list(self.z["settings"])
        self.ecg_ids = self.z["ecg_id"]
        self.rows = self.z["rows"]
        self.cuts = self.z["sqi_cuts"]
        self.pos = {int(e): i for i, e in enumerate(self.ecg_ids)}
        self._sig = {}
        sub = root / "data/processed/demo/signals"
        if (sub / "ids.npy").exists():               # hosted subset: row j of each file is ECG ids[j]
            self.sig_dir = sub
            self.sig_row = {self.pos[int(e)]: j for j, e in enumerate(np.load(sub / "ids.npy"))}
        else:
            self.sig_dir = root / "data/processed/corrupted"
            self.sig_row = None
        a = root / "data/processed/attr"
        self.pairs = pd.read_csv(a / "pairs.csv")
        self.attr = {m: np.load(a / f"{m}_ig.npz")["attr"] for m in ("resnet1d", "hubert")}
        sh = np.load(a / "lgbm_shap.npz")
        self.shap, self.shap_names = sh["contrib"], [str(n) for n in sh["names"]]

    # ---- record list -------------------------------------------------------------------------
    def labels(self, i: int) -> list[str]:
        return [c for c, y in zip(self.classes, self.z["Y"][i]) if y]

    def choices(self, show: str = "all") -> list[tuple[str, int]]:
        """Records with explanations first, then the rest of the test fold.
        show: "all", "explained", or a class code (records carrying that label)."""
        explained = list(dict.fromkeys(int(e) for e in self.pairs.ecg_id))
        rest = [int(e) for e in self.ecg_ids if int(e) not in set(explained)]
        ids = explained if show == "explained" else explained + rest
        if self.sig_row is not None:
            ids = [e for e in ids if self.pos[e] in self.sig_row]
        if show in self.classes:
            k = self.classes.index(show)
            ids = [e for e in ids if self.z["Y"][self.pos[e], k]]
        out = []
        for e in ids:
            i = self.pos[e]
            tag = " · explained" if e in explained else ""
            out.append((f"ECG {e} · {', '.join(self.labels(i)) or 'no label'}{tag}", e))
        return out

    def explainable_classes(self, ecg_id: int) -> list[str]:
        return list(self.pairs.loc[self.pairs.ecg_id == ecg_id, "class"])

    # ---- one view ----------------------------------------------------------------------------
    def signal(self, setting: str, i: int) -> np.ndarray:
        if setting not in self._sig:
            self._sig[setting] = np.load(self.sig_dir / f"{setting}.npy", mmap_mode="r")
        j = i if self.sig_row is None else self.sig_row[i]
        return np.asarray(self._sig[setting][j], dtype=np.float32)

    # ---- tables across conditions and models (cache only, no signals) ---------------------
    def answers(self, ecg_id: int, setting: str, model: str, trust: bool) -> dict:
        i = self.pos[int(ecg_id)]
        key = f"{model}/{setting}"
        q = float(self.z[f"q/{setting}"][i])
        return dict(answers=self.z[f"{key}/{'trust' if trust else 'std'}"][i], probs=self.z[f"{key}/prob"][i],
                    rerecord=bool(self.z[f"abstain/{setting}"][i]) and trust,
                    quality_bin=int(np.digitize(q, self.cuts)) + 1)

    def view(self, ecg_id: int, setting: str, model: str, trust: bool, explain: str | None = None) -> View:
        i = self.pos[int(ecg_id)]
        key = f"{model}/{setting}"
        ab = bool(self.z[f"abstain/{setting}"][i]) and trust
        answers = self.z[f"{key}/{'trust' if trust else 'std'}"][i]
        q = float(self.z[f"q/{setting}"][i])
        sig = self.signal(setting, i)
        flat = [LEADS[k] for k in range(12) if np.ptp(sig[k]) < 0.05]
        attribution = lead_contrib = None
        cls = None
        if setting == "clean":
            pr = self.pairs[(self.pairs.ecg_id == int(ecg_id)) & ((self.pairs["class"] == explain) if explain else True)]
            if len(pr):
                j, cls = int(pr.index[0]), str(pr["class"].iloc[0])
                if model in self.attr:
                    attribution = self.attr[model][j]
                    lead_contrib = attribution.sum(-1)
                elif model == "lgbm":
                    lead_of = np.array([next((k for k, l in enumerate(LEADS) if n.upper().startswith(l.upper() + "_")), -1)
                                        for n in self.shap_names])
                    lead_contrib = np.array([self.shap[j, lead_of == k].sum() for k in range(12)])
        return View(signal=sig, probs=self.z[f"{key}/prob"][i], answers=answers, truth=self.z["Y"][i],
                    rerecord=ab, quality=q, quality_bin=int(np.digitize(q, self.cuts)) + 1, n_bins=len(self.cuts) + 1,
                    flat_leads=flat, attribution=attribution, lead_contrib=lead_contrib, explained_class=cls)
