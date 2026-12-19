"""Phase 3a: extract frozen HuBERT-ECG embeddings once and cache them.

Usage: uv run python scripts/30_extract_hubert.py [--config configs/hubert.yaml] [--limit N]
Output: data/processed/hubert_emb_f16.npy, shape (N_records, n_windows, 13, 768), float16,
        row-aligned with X100_f16.npy / meta.csv. Resumable: a sidecar .progress file
        records how many rows are complete. The backbone is frozen (eval, no grad), so
        embedding every fold, test included, fits nothing and cannot leak labels.
"""
import argparse
import json
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch

from ecgcp.data.memmap import open_signals
from ecgcp.models import hubert_ecg as H
from ecgcp.train.trainer import rss_mb
from ecgcp.utils.common import load_config, resolve, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/hubert.yaml")
    ap.add_argument("--limit", type=int, default=None, help="only the first N records (smoke test)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    bc = cfg["backbone"]
    assert bc["repo_id"] == H.REPO_ID and bc["revision"] == H.REVISION, "config/backbone pin mismatch"
    set_seed(cfg["seed"])
    torch.use_deterministic_algorithms(False)

    X = open_signals(resolve(cfg["signals_path"]))
    N = len(X) if args.limit is None else min(args.limit, len(X))
    W = len(bc["windows_s"])
    model = H.load_backbone(str(resolve(bc["cache_dir"])), bc["device"])
    L, D = model.config.num_hidden_layers + 1, model.config.hidden_size

    out_path = resolve(cfg["embeddings_path"])
    if args.limit is not None:
        out_path = out_path.with_name(out_path.stem + f"_first{N}.npy")
    prog_path = out_path.with_suffix(".progress")
    done = int(prog_path.read_text()) if prog_path.exists() and out_path.exists() else 0
    if done:
        E = np.load(out_path, mmap_mode="r+")
        assert E.shape == (N, W, L, D), f"existing cache has shape {E.shape}"
    else:
        E = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(N, W, L, D))
    print(f"{N} records x {W} windows -> {out_path.name} {E.shape}; resuming at {done}")

    per_batch = max(1, bc["batch_windows"] // W)
    t0, last = time.time(), time.time()
    for i in range(done, N, per_batch):
        j = min(i + per_batch, N)
        x = np.concatenate([H.preprocess(np.asarray(X[r], np.float32), cfg["fs"], bc["windows_s"]) for r in range(i, j)])
        e = H.embed(model, torch.from_numpy(x).to(bc["device"])).float().cpu().numpy()
        assert np.isfinite(e).all(), f"non-finite embedding in rows {i}-{j}"
        E[i:j] = e.reshape(j - i, W, L, D).astype(np.float16)
        if time.time() - last > 30 or j == N:
            E.flush(); prog_path.write_text(str(j)); last = time.time()
            rate = (j - done) / (time.time() - t0)
            print(f"  {j}/{N} records | {rate * W:.0f} windows/s | eta {(N - j) / rate / 60:.1f} min | rss {rss_mb():.0f} MB", flush=True)
    E.flush(); prog_path.write_text(str(N))
    info = dict(repo_id=H.REPO_ID, revision=H.REVISION, n=N, windows_s=bc["windows_s"], layers=L, hidden=D,
                seconds=round(time.time() - t0, 1), device=bc["device"], torch=torch.__version__)
    json.dump(info, open(out_path.with_suffix(".json"), "w"), indent=2)
    print("done:", info)


if __name__ == "__main__":
    main()
