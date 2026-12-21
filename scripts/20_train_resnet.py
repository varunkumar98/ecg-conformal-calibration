"""Train xresnet1d from scratch, evaluate on folds 9 and 10.

Usage:
  uv run python scripts/20_train_resnet.py --benchmark     # time/memory estimate, no training
  uv run python scripts/20_train_resnet.py                 # full run (streams to dashboard)
Protocol: train folds 1-7, early stopping on fold 8 (dev macro AUROC), no refit.
Normalization: per-lead mean/std from training folds (data/processed/train_lead_stats.npz).
  uv run python scripts/20_train_resnet.py --seed 43       # extra seed -> *_seed43 outputs
Outputs: results/predictions/resnet1d_{val,test}.csv, results/tables/phase2_resnet1d_metrics.csv,
         data/checkpoints/resnet1d_seed<seed>.pt, results/runs/live/<run_id>/
"""
import argparse
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from torch.utils.data import DataLoader

from ecgcp.data.dataset import ECGMemmap
from ecgcp.data.splits import load_meta, split_frames
from ecgcp.eval.metrics import bootstrap_metrics, format_ci, per_class_metrics
from ecgcp.eval.predictions import save_predictions
from ecgcp.models.xresnet1d import XResNet1d, n_params
from ecgcp.train.trainer import fit, mps_mb, predict_logits, rss_mb
from ecgcp.utils.common import get_device, load_config, log_run, resolve, set_seed
from ecgcp.utils.live import LiveLogger

NAME = "resnet1d"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/resnet1d.yaml")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    # Non-default seeds write to separate files so they never overwrite the primary run:
    # predictions resnet1d_seed<N>_*.csv, table results/tables/seeds/.
    suffix = ""
    if args.seed is not None and args.seed != cfg["seed"]:
        cfg["seed"], suffix = args.seed, f"_seed{args.seed}"
    dcfg = load_config(cfg["data_config"])
    tc = cfg["train"]
    set_seed(cfg["seed"])
    C = dcfg["classes"]
    device = get_device()
    proc = resolve(dcfg["processed_dir"])
    X = np.load(proc / "X100_f16.npy", mmap_mode="r")
    stats = np.load(proc / "train_lead_stats.npz")
    meta = load_meta(dcfg)
    S = split_frames(meta, dcfg, es_fold=tc["early_stopping_fold"])

    def ds(df):
        return ECGMemmap(X, df.row.values, df[C].values, stats["mean"], stats["std"])

    g = torch.Generator().manual_seed(cfg["seed"])
    train_loader = DataLoader(ds(S["train_inner"]), batch_size=tc["batch_size"], shuffle=True,
                              num_workers=tc["num_workers"], generator=g, drop_last=True)
    mk = lambda df: DataLoader(ds(df), batch_size=128, shuffle=False, num_workers=0)
    model = XResNet1d(12, len(C), **cfg["model"])
    print(f"device {device} | params {n_params(model)/1e6:.2f}M | "
          f"train {len(S['train_inner'])} dev {len(S['dev'])}")

    if args.benchmark:
        model.to(device).train()
        opt = torch.optim.AdamW(model.parameters(), 1e-3)
        lossf = torch.nn.BCEWithLogitsLoss()
        times = []
        for i, (x, y) in enumerate(train_loader):
            t = time.time()
            x, y = x.to(device), y.to(device)
            loss = lossf(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss.item()  # wait for the device so the step time is accurate
            times.append(time.time() - t)
            if i == 40:
                break
        t_data = time.time()
        for i, _ in enumerate(train_loader):
            if i == 40:
                break
        data_s = (time.time() - t_data) / 40
        step = np.median(times[5:])
        t = time.time()
        predict_logits(model, mk(S["dev"]), device)
        eval_s = time.time() - t
        ep = len(train_loader) * (step + data_s) + eval_s
        print(f"step {step*1000:.0f} ms + data {data_s*1000:.0f} ms/batch | dev eval {eval_s:.0f}s")
        print(f"epoch ~{ep/60:.1f} min | {tc['max_epochs']} epochs max ~{ep*tc['max_epochs']/60:.0f} min "
              f"| RSS {rss_mb():.0f} MB | MPS driver {mps_mb():.0f} MB")
        return

    run_id = f"{NAME}_seed{cfg['seed']}_{time.strftime('%Y%m%d-%H%M%S')}"
    live = LiveLogger(run_id, NAME, cfg, meta={"params_M": n_params(model) / 1e6,
                                               "n_train": len(S["train_inner"]),
                                               "n_dev": len(S["dev"]), "classes": C})
    try:
        t0 = time.time()
        model, best, hist = fit(model, train_loader, mk(S["dev"]), device, C, live,
                                tc["max_epochs"], tc["lr"], tc["weight_decay"], tc["patience"],
                                tc["log_every"])
        train_s = time.time() - t0
        ck = resolve(cfg["checkpoint_dir"])
        ck.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "config": cfg, "best": best["epoch"]},
                   ck / f"{NAME}_seed{cfg['seed']}.pt")
        live.update(state="evaluating")
        preds = {}
        for split in ["val", "test"]:
            L, Y = predict_logits(model, mk(S[split]), device)
            save_predictions(NAME + suffix, split, S[split], L, C)
            preds[split] = (Y, 1 / (1 + np.exp(-L)))
        m_val = per_class_metrics(*preds["val"], C)
        bs = bootstrap_metrics(*preds["test"], S["test"].patient_id.values, C,
                               n_boot=cfg["bootstrap"]["n_boot"], seed=cfg["seed"])
        bs.insert(0, "model", NAME)
        tdir = resolve("results/tables") / ("seeds" if suffix else "")
        tdir.mkdir(parents=True, exist_ok=True)
        bs.round(4).to_csv(tdir / f"phase2_{NAME}{suffix}_metrics.csv")
        print("\nTEST (fold 10), patient-level bootstrap 95% CI")
        for c in C + ["macro"]:
            print(f"  {c:6s} AUROC {format_ci(bs, f'auroc_{c}')}   AUPRC {format_ci(bs, f'auprc_{c}')}")
        print(f"  Brier (macro) {format_ci(bs, 'brier_macro')}")
        print(f"VAL (fold 9) macro AUROC {m_val['auroc_macro']:.3f}")
        final = {f"test_{k}": round(v, 4) for k, v in bs.estimate.items()}
        exact = {f"test_{k}": float(v) for k, v in bs.estimate.items()}   # unrounded for the monitor
        live.event("final", **exact, val_auroc_macro=m_val["auroc_macro"])
        live.close("finished", train_s=train_s, test_auroc_macro=exact["test_auroc_macro"])
        log_run(NAME, cfg, {**final, **{f"val_{k}": round(v, 4) for k, v in m_val.items()},
                            "best_epoch": best["epoch"], "best_dev_auroc": round(best["auroc"], 4),
                            "train_seconds": round(train_s, 1), "run_id": run_id}, seed=cfg["seed"])
    except BaseException as e:
        live.close("failed", error=repr(e))
        raise


if __name__ == "__main__":
    main()
