"""Frozen HuBERT-ECG backbone: preprocessing + embedding extraction.

Preprocessing reproduces the authors' pipeline (github.com/Edoar-do/HuBERT-ECG,
``hubert_ecg/utils.py::ecg_preprocessing`` and ``hubert_ecg/dataset.py``):

1. FIR band-pass 0.05-47 Hz at the native rate (numtaps = int(0.3 * fs), made odd), zero-phase
   (biosppy ``filter_signal`` = ``firwin`` + ``filtfilt``).
2. FFT-resample to 500 Hz.
3. Per-lead min-max scaling to [-1, 1] over the whole record.
4. Crop a 5 s window (2500 samples @ 500 Hz).
5. Flatten lead-major (12 * 2500) and ``scipy.signal.decimate`` by 5 -> 6000 samples
   (12 leads x 5 s at 100 Hz, concatenated), which is what pre-training used.

The backbone is a plain ``transformers.HubertModel``; the checkpoint's extra
pre-training heads (``final_proj``, ``label_embedding``) are dropped, so the
authors' package (and its wandb/opencv/... dependencies) is not needed.
"""
from __future__ import annotations

import json

import numpy as np
import torch
from scipy import signal

REPO_ID = "Edoardo-Coppola/hubert-ecg-base"
REVISION = "8ffa1ad3593366ca45f5351d75317d4ff8f14465"   # pinned Hub commit
FS_MODEL = 500            # rate the pipeline resamples to before decimation
WIN_S = 5                 # model window length in seconds
DECIMATE = 5              # pre-training used downsampling_factor=5
HEAD_KEYS = ("final_proj.", "label_embedding.")


def bandpass(x: np.ndarray, fs: int, band=(0.05, 47.0)) -> np.ndarray:
    """Zero-phase FIR band-pass, same design as biosppy ``filter_signal(ftype='FIR')``."""
    numtaps = int(0.3 * fs)
    numtaps += numtaps % 2 == 0          # biosppy rounds an even order up to odd
    b = signal.firwin(numtaps, [band[0] / (fs / 2), band[1] / (fs / 2)], pass_zero=False)
    return signal.filtfilt(b, [1.0], x, axis=-1)


def minmax_scale(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    lo, hi = x.min(axis=-1, keepdims=True), x.max(axis=-1, keepdims=True)
    return 2 * (x - lo) / (hi - lo + eps) - 1


def preprocess(record: np.ndarray, fs: int, starts_s=(0, 5)) -> np.ndarray:
    """(12, T) mV at ``fs`` -> (len(starts_s), 6000) float32 model inputs."""
    x = bandpass(record.astype(np.float64), fs)
    x = signal.resample(x, int(x.shape[-1] * FS_MODEL / fs), axis=-1)
    x = minmax_scale(x)
    n = WIN_S * FS_MODEL
    out = []
    for s in starts_s:
        w = x[:, int(s * FS_MODEL): int(s * FS_MODEL) + n]
        assert w.shape[-1] == n, f"window at {s}s is shorter than {WIN_S}s"
        out.append(signal.decimate(w.reshape(-1), DECIMATE))
    return np.stack(out).astype(np.float32)


def load_backbone(cache_dir: str | None = None, device: str = "cpu"):
    """Download (once) and load the frozen backbone in eval mode."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import HubertConfig, HubertModel

    kw = dict(repo_id=REPO_ID, revision=REVISION, cache_dir=cache_dir)
    cfg = json.load(open(hf_hub_download(filename="config.json", **kw)))
    for k in ("auto_map", "architectures", "model_type", "ensemble_length", "vocab_sizes"):
        cfg.pop(k, None)
    config = HubertConfig(**cfg)
    model = HubertModel(config)
    state = load_file(hf_hub_download(filename="model.safetensors", **kw))
    state = {k: v for k, v in state.items() if not k.startswith(HEAD_KEYS)}
    missing, unexpected = model.load_state_dict(state, strict=False)
    # masked_spec_embed is only used for SpecAugment during training
    missing = [k for k in missing if k != "masked_spec_embed"]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    model.eval().requires_grad_(False)
    return model.to(device)


@torch.no_grad()
def embed(model, x: torch.Tensor) -> torch.Tensor:
    """(B, 6000) -> (B, n_layers + 1, hidden) time-mean-pooled hidden states."""
    out = model(x, output_hidden_states=True)
    return torch.stack(out.hidden_states, dim=1).mean(dim=2)
