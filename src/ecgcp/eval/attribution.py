"""Attribution utilities for Phase 7 (saliency).

Integrated Gradients (Captum) is computed on each model's *logit* for one class, from a flat-line
baseline in the model's own input space:
  - xResNet1d: zeros after train-fold per-lead standardization (= the train-mean signal per lead);
  - HuBERT-ECG probe: zeros in the preprocessed, min-max scaled input (mid-range flat line).
Attributions for HuBERT are taken w.r.t. the preprocessed input (band-passed, resampled, scaled,
decimated). That input is 12 leads x 500 samples per 5 s window, i.e. 100 Hz, so it maps one-to-one
onto the original (12, 1000) lead x time grid without differentiating through the preprocessing.
LightGBM uses exact TreeSHAP (LightGBM's pred_contrib), also on the logit scale.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

N_LEADS = 12


class HubertProbeHead(nn.Module):
    """Frozen HuBERT-ECG truncated after `layer`, time-mean-pooled, averaged over windows, then the
    standardized linear probe: logits = ((mean_w h_w) - mu) / sd @ W.T + b.
    Input (B, n_windows, 6000) -> (B, K) logits. Amplitude features are not part of this head."""

    def __init__(self, backbone, layer: int, mu, sd, coef, intercept):
        super().__init__()
        self.bb = backbone
        self.bb.encoder.layers = self.bb.encoder.layers[:layer]       # post-norm: output == hidden_states[layer]
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
        self.register_buffer("mu", f(mu)); self.register_buffer("sd", f(sd))
        self.register_buffer("W", f(coef)); self.register_buffer("b", f(intercept))

    def embed(self, x):
        B, n_w, T = x.shape
        h = self.bb(x.reshape(B * n_w, T)).last_hidden_state.mean(1)    # (B*n_w, H)
        return h.reshape(B, n_w, -1).mean(1)

    def forward(self, x):
        return ((self.embed(x) - self.mu) / self.sd) @ self.W.T + self.b


def integrated_gradients(model: nn.Module, x: torch.Tensor, target: int, n_steps: int,
                         internal_batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """IG from a zero baseline. Returns (attributions like x, gap (N, 2)), where gap[:, 0] is the
    absolute completeness error |sum(attr) - (f(x) - f(0))| in logit units and gap[:, 1] is the
    span |f(x) - f(0)| it should be judged against (a relative error is unstable when the span ~ 0)."""
    from captum.attr import IntegratedGradients

    x = x.detach().requires_grad_(True)
    base = torch.zeros_like(x)
    attr, delta = IntegratedGradients(model).attribute(
        x, baselines=base, target=target, n_steps=n_steps, method="gausslegendre",
        internal_batch_size=internal_batch_size, return_convergence_delta=True)
    with torch.no_grad():
        span = (model(x)[:, target] - model(base)[:, target]).abs()
    gap = torch.stack([delta.abs().float(), span.float()], 1).detach().cpu().numpy()
    return attr.detach().cpu().float().numpy(), gap


def hubert_to_grid(a: np.ndarray, n_leads: int = N_LEADS) -> np.ndarray:
    """(N, n_windows, 6000) lead-major model-input attributions -> (N, 12, n_windows * 500),
    windows concatenated in time (windows start at 0 s and 5 s, so this is the 10 s record)."""
    N, n_w, T = a.shape
    return a.reshape(N, n_w, n_leads, T // n_leads).transpose(0, 2, 1, 3).reshape(N, n_leads, -1)


def lead_shares(a: np.ndarray) -> np.ndarray:
    """(N, 12, T) attributions -> (N, 12) share of total |attribution| per lead (rows sum to 1)."""
    m = np.abs(a).sum(-1)
    return m / m.sum(1, keepdims=True).clip(1e-12)


def shap_lead_shares(contrib: np.ndarray, names: list[str], leads: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """TreeSHAP contributions (N, F) (bias column removed) -> per-lead |SHAP| share among
    lead-specific features (N, 12), and the share of total |SHAP| on lead-agnostic features (N,)."""
    a = np.abs(contrib)
    lead_of = [next((i for i, l in enumerate(leads) if n.upper().startswith(l.upper() + "_")), -1) for n in names]
    lead_of = np.array(lead_of)
    per = np.stack([a[:, lead_of == i].sum(1) for i in range(len(leads))], 1)
    tot = a.sum(1).clip(1e-12)
    return per / per.sum(1, keepdims=True).clip(1e-12), a[:, lead_of < 0].sum(1) / tot


def lead_contributions(a: np.ndarray) -> np.ndarray:
    """(N, 12, T) signed attributions -> (N, 12) signed contribution of each lead to the logit
    (IG completeness: these sum to f(x) - f(baseline))."""
    return a.sum(-1)


def shap_lead_contributions(contrib: np.ndarray, names: list[str], leads: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Signed TreeSHAP (N, F) -> per-lead summed contribution (N, 12) and lead-agnostic total (N,)."""
    lead_of = np.array([next((i for i, l in enumerate(leads) if n.upper().startswith(l.upper() + "_")), -1) for n in names])
    return np.stack([contrib[:, lead_of == i].sum(1) for i in range(len(leads))], 1), contrib[:, lead_of < 0].sum(1)


def beat_profile(a: np.ndarray, rpeaks: list[np.ndarray], pre: int, post: int,
                 signed: bool = False, normalize: bool = True) -> np.ndarray:
    """Beat-aligned attribution summed over leads (|a| unless signed). For each record, average the
    windows [r - pre, r + post) around its R peaks; if normalize, scale each profile to sum to 1.
    Returns (N, pre + post); rows of NaN for records without a usable beat."""
    s = (a if signed else np.abs(a)).sum(1)                           # (N, T)
    out = np.full((len(s), pre + post), np.nan)
    for i, r in enumerate(rpeaks):
        r = np.asarray(r, int)
        r = r[(r - pre >= 0) & (r + post <= s.shape[1])]
        if len(r):
            prof = np.mean([s[i, k - pre:k + post] for k in r], 0)
            out[i] = prof / max(prof.sum(), 1e-12) if normalize else prof
    return out
