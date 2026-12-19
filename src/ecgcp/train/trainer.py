"""Supervised multi-label trainer (BCE) with early stopping on the inner dev fold.

Logs to the dashboard via LiveLogger and keeps the best checkpoint by dev macro AUROC.
"""
from __future__ import annotations

import copy
import resource
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20   # bytes on macOS


def mps_mb() -> float:
    try:
        return torch.mps.driver_allocated_memory() / 2**20
    except Exception:
        return float("nan")


@torch.no_grad()
def predict_logits(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    outs, ys = [], []
    for x, y in loader:
        outs.append(model(x.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(outs).numpy(), torch.cat(ys).numpy()


def macro_auroc(y, logits, classes):
    per = {c: roc_auc_score(y[:, k], logits[:, k]) for k, c in enumerate(classes)}
    return float(np.mean(list(per.values()))), per


def fit(model, train_loader, dev_loader, device, classes, live, max_epochs=40, lr=1e-3,
        weight_decay=1e-2, patience=8, log_every=20, grad_clip=1.0):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=max_epochs,
                                                steps_per_epoch=steps_per_epoch, pct_start=0.2)
    loss_fn = nn.BCEWithLogitsLoss()
    best = {"auroc": -1.0, "epoch": -1, "state": None}
    history, bad, t_start = [], 0, time.time()
    live.update(state="running", max_epochs=max_epochs, steps_per_epoch=steps_per_epoch,
                device=str(device))
    for epoch in range(1, max_epochs + 1):
        model.train()
        t_ep, run_loss, n_seen = time.time(), 0.0, 0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            run_loss += loss.item() * len(x)
            n_seen += len(x)
            if step % log_every == 0 or step == steps_per_epoch:
                el = time.time() - t_ep
                done = (epoch - 1) * steps_per_epoch + step
                total = max_epochs * steps_per_epoch
                rate = done / (time.time() - t_start)
                live.event("step", epoch=epoch, step=step, global_step=done,
                           loss=loss.item(), lr=sched.get_last_lr()[0],
                           samples_per_s=n_seen / max(el, 1e-6))
                live.update(epoch=epoch, step=step, global_step=done,
                            eta_s=(total - done) / max(rate, 1e-6), rss_mb=rss_mb(),
                            mps_mb=mps_mb(), samples_per_s=n_seen / max(el, 1e-6))
        train_loss = run_loss / n_seen
        dev_logits, dev_y = predict_logits(model, dev_loader, device)
        dev_loss = float(loss_fn(torch.from_numpy(dev_logits), torch.from_numpy(dev_y)))
        auc, per = macro_auroc(dev_y, dev_logits, classes)
        improved = auc > best["auroc"]
        if improved:
            best = {"auroc": auc, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            bad = 0
        else:
            bad += 1
        rec = {"epoch": epoch, "train_loss": train_loss, "dev_loss": dev_loss,
               "dev_auroc_macro": auc, **{f"dev_auroc_{c}": v for c, v in per.items()},
               "epoch_s": time.time() - t_ep, "best": improved}
        history.append(rec)
        live.event("epoch", **rec)
        live.update(best_epoch=best["epoch"], best_dev_auroc=best["auroc"],
                    last_dev_auroc=auc, rss_mb=rss_mb(), mps_mb=mps_mb())
        print(f"ep {epoch:2d} train {train_loss:.4f} dev {dev_loss:.4f} AUROC {auc:.4f}"
              f"{' *' if improved else ''} ({rec['epoch_s']:.0f}s)", flush=True)
        if bad >= patience:
            live.event("early_stop", epoch=epoch, best_epoch=best["epoch"])
            break
    model.load_state_dict(best["state"])
    return model, best, history
