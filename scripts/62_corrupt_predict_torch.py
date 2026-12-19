"""Phase 6c: xResNet1d and HuBERT-ECG probe predictions on every corrupted test set.

Usage: uv run python scripts/62_corrupt_predict_torch.py
- ResNet: the saved seed-42 checkpoint, train-fold lead standardization.
- HuBERT: frozen backbone re-embeds each corrupted set (selected layer only is kept); the two
  probes (hubert, hubert_amp) were not saved, so they are refit on folds 1-8 from the cached
  clean embeddings with the selected (layer, C) and checked against the saved clean test logits.
Output: results/predictions/corrupt/{resnet1d,hubert,hubert_amp}_<setting>_test.csv
"""
import argparse
import json
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader

from ecgcp.data import corruptions as cr
from ecgcp.data.dataset import ECGMemmap
from ecgcp.data.memmap import open_signals
from ecgcp.data.splits import load_meta, split_frames
from ecgcp.eval.predictions import load_predictions, save_predictions
from ecgcp.features.amplitude import lead_log_amplitudes
from ecgcp.models import hubert_ecg as H
from ecgcp.models.linear_probe import LinearProbe, Standardizer
from ecgcp.models.xresnet1d import XResNet1d
from ecgcp.train.trainer import predict_logits
from ecgcp.utils.common import load_config, resolve, set_seed


def last_run(name):
    return json.load(open(sorted(resolve("results/runs").glob(f"*_{name}.json"))[-1]))


def check(name, test, L, C, tol, split="test"):
    saved, _, _ = load_predictions(name, split, C)
    d = np.abs(L - saved.loc[test.index, [f"logit_{c}" for c in C]].values).max()
    print(f"{name}: clean logits vs saved, max |diff| = {d:.2e}")
    assert d < tol, f"{name} does not reproduce its saved predictions"


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default=None, help="folder of <name>.npy signal copies + rows.npy (default: Phase 6 corrupted test sets)")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--names", nargs="+", default=None, help="which <name>.npy files (default: Phase 6 settings)")
    ap.add_argument("--prefix", default="corrupt", help="predictions go to results/predictions/<prefix>/")
    return ap.parse_args()


def main():
    args = parse()
    ccfg = load_config("configs/corruptions.yaml")
    hcfg = load_config("configs/hubert.yaml")
    dcfg = load_config(ccfg["data_config"])
    set_seed(ccfg["seed"])
    C = dcfg["classes"]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    S = split_frames(load_meta(dcfg), dcfg)
    test, train = S[args.split].sort_values("row"), S["train"]
    cdir = resolve(args.in_dir or ccfg["out_dir"])
    names = args.names or [x["name"] for x in cr.settings(ccfg)]
    assert np.array_equal(np.load(cdir / "rows.npy"), test.row.values)
    out = resolve(f"results/predictions/{args.prefix}"); out.mkdir(parents=True, exist_ok=True)

    # ResNet
    ck = torch.load(resolve("data/checkpoints/resnet1d_seed42.pt"), map_location="cpu", weights_only=False)
    net = XResNet1d(12, len(C), **ck["config"]["model"]); net.load_state_dict(ck["state_dict"]); net.to(dev).eval()
    stats = np.load(resolve("data/processed/train_lead_stats.npz"))

    # HuBERT probes, refit from cached clean embeddings (folds 1-8)
    E = np.load(resolve(hcfg["embeddings_path"]), mmap_mode="r")
    amp_all = lead_log_amplitudes(open_signals(resolve(hcfg["signals_path"])))
    probes = {}
    for name, use_amp in [("hubert", False), ("hubert_amp", True)]:
        r = last_run(name)
        layer, Cr = int(r["layer"]), float(r["C"])
        F = E[:, :, layer, :].astype(np.float32).mean(1)
        F = np.hstack([F, amp_all]) if use_amp else F
        sc = Standardizer().fit(F[train.row.values])
        p = LinearProbe(C=Cr, max_iter=hcfg["probe"]["max_iter"]).fit(sc.transform(F[train.row.values]), train[C].values.astype(float))
        check(name, test, p.decision_function(sc.transform(F[test.row.values])), C, 1e-6, args.split)
        probes[name] = (layer, use_amp, sc, p)
    backbone = H.load_backbone(str(resolve(hcfg["backbone"]["cache_dir"])), dev)
    bw = hcfg["backbone"]["batch_windows"] // len(hcfg["backbone"]["windows_s"])

    with torch.no_grad():
        for name_ in names:
            s = {"name": name_, "kind": "clean" if name_ == "clean" else "other"}
            t0 = time.time()
            Xs = np.load(cdir / f"{s['name']}.npy")
            ds = ECGMemmap(Xs, np.arange(len(Xs)), test[C].values, stats["mean"], stats["std"])
            Lr, _ = predict_logits(net, DataLoader(ds, batch_size=128, shuffle=False), dev)
            if s["kind"] == "clean":
                check("resnet1d", test, Lr, C, 1e-3, args.split)          # MPS kernels: tiny float differences
            save_predictions(f"{args.prefix}/resnet1d_{s['name']}", args.split, test, Lr, C)

            layers = sorted({v[0] for v in probes.values()})
            emb = {l: np.zeros((len(Xs), E.shape[-1]), np.float32) for l in layers}
            for i in range(0, len(Xs), bw):
                x = np.concatenate([H.preprocess(Xs[j].astype(np.float32), ccfg["fs"], hcfg["backbone"]["windows_s"])
                                    for j in range(i, min(i + bw, len(Xs)))])
                e = H.embed(backbone, torch.from_numpy(x).to(dev)).float().cpu().numpy()
                e = e.reshape(-1, len(hcfg["backbone"]["windows_s"]), *e.shape[1:])
                for l in layers:
                    emb[l][i:i + len(e)] = e[:, :, l, :].astype(np.float16).astype(np.float32).mean(1)   # match cache precision
            amp = lead_log_amplitudes(Xs)
            for name, (layer, use_amp, sc, p) in probes.items():
                Fs = np.hstack([emb[layer], amp]) if use_amp else emb[layer]
                L = p.decision_function(sc.transform(Fs))
                if s["kind"] == "clean":
                    check(name, test, L, C, 5e-3, args.split)
                save_predictions(f"{args.prefix}/{name}_{s['name']}", args.split, test, L, C)
            print(f"  {s['name']:14s} {time.time() - t0:5.1f}s", flush=True)


if __name__ == "__main__":
    main()
