"""Phase 7a: Integrated Gradients for xResNet1d and the HuBERT-ECG probe, plus a lead-deletion
faithfulness test and a model-randomization sanity test.

Usage: uv run python scripts/70_attributions.py [--models resnet1d hubert]
Record-class pairs: `per_class` random test-fold positives per class (seeded), identical for every
model. The target is that class's logit. See src/ecgcp/eval/attribution.py for baselines.
Output: data/processed/attr/pairs.csv, <model>_ig.npz (attr (N,12,1000) float16, gap, logits,
        deletion logits for zeroing each lead) and resnet1d_random_ig.npz.
"""
import argparse
import json
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import pandas as pd
import torch

from ecgcp.data.memmap import open_signals
from ecgcp.data.splits import load_meta, split_frames
from ecgcp.eval import attribution as at
from ecgcp.eval.predictions import load_predictions
from ecgcp.models import hubert_ecg as H
from ecgcp.models.linear_probe import LinearProbe, Standardizer
from ecgcp.models.xresnet1d import XResNet1d
from ecgcp.utils.common import load_config, resolve, set_seed


def make_pairs(test, C, k, seed):
    rng = np.random.default_rng(seed)
    out = []
    for ci, c in enumerate(C):
        pos = test[test[c] == 1]
        pick = rng.choice(len(pos), size=min(k, len(pos)), replace=False)
        out += [{"row": r, "ecg_id": e, "class": c, "class_idx": ci} for e, r in pos.iloc[np.sort(pick)].row.items()]
    return pd.DataFrame(out)


def report(tag, G):
    rel = G[:, 0] / np.maximum(G[:, 1], 1.0)
    print(f"  {tag}: completeness |error| median {np.median(G[:, 0]):.4f} max {G[:, 0].max():.4f} logits; "
          f"relative to max(span, 1): median {np.median(rel):.4f} max {rel.max():.4f}; span median {np.median(G[:, 1]):.2f}")


def zero_each_lead(x):
    """(12, T) -> (12, 12, T): copy i has lead i flat."""
    z = np.repeat(x[None], 12, 0)
    z[np.arange(12), np.arange(12)] = 0.0
    return z


def run_resnet(net, X, pairs, st, cfg, dev, tag):
    std = lambda a: ((a - st["mean"][:, None]) / st["std"][:, None]).astype(np.float32)
    A, G, LG, DEL = [], [], [], []
    for c, grp in pairs.groupby("class_idx", sort=True):
        xs = np.stack([np.asarray(X[r], np.float32) for r in grp.row])
        xt = torch.from_numpy(np.stack([std(x) for x in xs])).to(dev)
        a, g = at.integrated_gradients(net, xt, int(c), cfg["ig"]["resnet_steps"], cfg["ig"]["resnet_internal_batch"])
        with torch.no_grad():
            lg = net(xt)[:, c].cpu().numpy()
            dl = np.stack([net(torch.from_numpy(np.stack([std(z) for z in zero_each_lead(x)])).to(dev))[:, c].cpu().numpy() for x in xs])
        A.append(a); G.append(g); LG.append(lg); DEL.append(dl)
    order = np.argsort(np.concatenate([g.index.values for _, g in pairs.groupby("class_idx", sort=True)]))
    cat = lambda L: np.concatenate(L)[order]
    report(tag, cat(G))
    return cat(A), cat(G), cat(LG), cat(DEL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/saliency.yaml")
    ap.add_argument("--models", nargs="+", default=["resnet1d", "hubert"])
    ap.add_argument("--refine", action="store_true",
                    help="HuBERT only: recompute IG with refine_steps for pairs whose completeness error exceeds "
                         "refine_tol x max(span, 1), keeping whichever run has the smaller error")
    args = ap.parse_args()
    cfg = load_config(args.config)
    dcfg = load_config(cfg["data_config"])
    hcfg = load_config("configs/hubert.yaml")
    set_seed(cfg["seed"])
    C = dcfg["classes"]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    S = split_frames(load_meta(dcfg), dcfg)
    test, train = S["test"], S["train"]
    assert set(test.strat_fold) == set(dcfg["splits"]["test_folds"])
    out = resolve(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    pairs = make_pairs(test, C, cfg["per_class"], cfg["seed"])
    pairs.to_csv(out / "pairs.csv", index=False)
    X = open_signals(resolve(cfg["signals_path"]))
    print(f"{len(pairs)} record-class pairs, {pairs.row.nunique()} records")

    if "resnet1d" in args.models:
        ck = torch.load(resolve("data/checkpoints/resnet1d_seed42.pt"), map_location="cpu", weights_only=False)
        st = np.load(resolve("data/processed/train_lead_stats.npz"))
        for tag, load in [("resnet1d", True), ("resnet1d_random", False)]:
            torch.manual_seed(cfg["seed"])
            net = XResNet1d(12, len(C), **ck["config"]["model"])
            if load:
                net.load_state_dict(ck["state_dict"])
            net.to(dev).eval()
            t0 = time.time()
            a, g, lg, dl = run_resnet(net, X, pairs, st, cfg, dev, tag)
            if load:
                saved, _, _ = load_predictions("resnet1d", "test", C)
                ref = saved.loc[pairs.ecg_id, [f"logit_{c}" for c in C]].values[np.arange(len(pairs)), pairs.class_idx]
                assert np.abs(lg - ref).max() < 1e-3, "ResNet logits differ from saved predictions"
            np.savez_compressed(out / f"{tag}_ig.npz", attr=a.astype(np.float16), gap=g, logit=lg, deletion_logits=dl)
            print(f"  {tag}: {time.time() - t0:.0f}s")

    if "hubert" in args.models:
        r = json.load(open(sorted(resolve("results/runs").glob("*_hubert.json"))[-1]))
        layer, Cr = int(r["layer"]), float(r["C"])
        E = np.load(resolve(hcfg["embeddings_path"]), mmap_mode="r")
        F = E[:, :, layer, :].astype(np.float32).mean(1)
        sc = Standardizer().fit(F[train.row.values])
        probe = LinearProbe(C=Cr, max_iter=hcfg["probe"]["max_iter"]).fit(sc.transform(F[train.row.values]), train[C].values.astype(float))
        np.savez(resolve("data/checkpoints/hubert_probe.npz"), layer=layer, C=Cr, mu=sc.mean_, sd=sc.std_,
                 coef=probe.coef_, intercept=probe.intercept_)
        head = at.HubertProbeHead(H.load_backbone(str(resolve(hcfg["backbone"]["cache_dir"])), dev), layer,
                                  sc.mean_, sc.std_, probe.coef_, probe.intercept_).to(dev).eval()
        win = tuple(hcfg["backbone"]["windows_s"])
        pre = lambda x: H.preprocess(x, cfg["fs"], win)
        saved, _, _ = load_predictions("hubert", "test", C)
        ref_all = saved.loc[pairs.ecg_id, [f"logit_{c}" for c in C]].values[np.arange(len(pairs)), pairs.class_idx]
        if args.refine:
            prev = dict(np.load(out / "hubert_ig.npz"))
            G = prev["gap"]; steps = prev.get("steps", np.full(len(G), cfg["ig"]["hubert_steps"]))
            todo = np.flatnonzero(G[:, 0] / np.maximum(G[:, 1], 1) > cfg["ig"]["refine_tol"])
            print(f"refining {len(todo)} pairs at {cfg['ig']['refine_steps']} steps", flush=True)
            t0 = time.time()
            for n, i in enumerate(todo):
                p = pairs.iloc[i]
                xt = torch.from_numpy(pre(np.asarray(X[p.row], np.float32))[None]).to(dev)
                a, g = at.integrated_gradients(head, xt, int(p.class_idx), cfg["ig"]["refine_steps"], cfg["ig"]["hubert_internal_batch"])
                if g[0, 0] < G[i, 0]:
                    prev["attr"][i] = at.hubert_to_grid(a)[0].astype(np.float16); G[i] = g[0]; steps[i] = cfg["ig"]["refine_steps"]
                if (n + 1) % 10 == 0:
                    print(f"  {n + 1}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)
            prev["gap"], prev["steps"] = G, steps
            report("hubert (refined)", G)
            np.savez_compressed(out / "hubert_ig.npz", **prev)
            return
        A, G, LG, DEL = [], [], [], []
        t0 = time.time()
        for i, p in enumerate(pairs.itertuples()):
            x = np.asarray(X[p.row], np.float32)
            xt = torch.from_numpy(pre(x)[None]).to(dev)
            a, g = at.integrated_gradients(head, xt, p.class_idx, cfg["ig"]["hubert_steps"], cfg["ig"]["hubert_internal_batch"])
            with torch.no_grad():
                lg = head(xt)[0, p.class_idx].item()
                zt = torch.from_numpy(np.stack([pre(z) for z in zero_each_lead(x)])).to(dev)
                dl = head(zt)[:, p.class_idx].cpu().numpy()
            assert abs(lg - ref_all[i]) < 2e-2, f"HuBERT head logit off for row {p.row}"
            A.append(at.hubert_to_grid(a)[0]); G.append(g[0]); LG.append(lg); DEL.append(dl)
            if (i + 1) % 20 == 0:
                el = time.time() - t0
                print(f"  hubert {i + 1}/{len(pairs)}  {el / 60:.1f} min, eta {el / (i + 1) * (len(pairs) - i - 1) / 60:.1f} min", flush=True)
        G = np.array(G)
        report("hubert", G)
        np.savez_compressed(out / "hubert_ig.npz", attr=np.stack(A).astype(np.float16), gap=G, logit=np.array(LG),
                            deletion_logits=np.stack(DEL))


if __name__ == "__main__":
    main()
