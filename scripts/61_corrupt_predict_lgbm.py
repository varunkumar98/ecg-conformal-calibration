"""Phase 6b: LightGBM predictions on every corrupted test set.

Usage: uv run python scripts/61_corrupt_predict_lgbm.py
Runs in its own process (LightGBM's libomp and torch can't share one on macOS).
The Phase 1 model was not saved, so it is refit with the identical deterministic config and
checked against the saved clean test predictions before use. Features are re-extracted with
neurokit2 from each corrupted signal set.
Output: results/predictions/corrupt/lgbm_<setting>_test.csv
"""
import argparse
import json
import time

import numpy as np

from ecgcp.data import corruptions as cr
from ecgcp.data.splits import load_meta, split_frames
from ecgcp.eval.predictions import load_predictions, save_predictions
from ecgcp.features.handcrafted import extract_all
from ecgcp.models.lgbm import OVRLightGBM
from ecgcp.utils.common import load_config, resolve, set_seed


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
    cfg = load_config("configs/lgbm.yaml")
    dcfg = load_config(cfg["data_config"])
    set_seed(cfg["seed"])
    C = dcfg["classes"]
    fpath = resolve(cfg["features_path"])
    F = np.load(fpath)
    fnames = json.load(open(fpath.with_name(fpath.stem + "_columns.json")))
    S = split_frames(load_meta(dcfg), dcfg, es_fold=cfg["early_stopping_fold"])
    test = S[args.split].sort_values("row")
    cdir = resolve(args.in_dir or ccfg["out_dir"])
    names = args.names or [x["name"] for x in cr.settings(ccfg)]
    assert np.array_equal(np.load(cdir / "rows.npy"), test.row.values)

    xy = lambda df: (F[df.row.values], df[C].values.astype(np.float32))
    model = OVRLightGBM(cfg["lgbm_params"], cfg["max_rounds"], cfg["early_stopping_rounds"], cfg["eval_metric"], cfg["seed"])
    model.fit(*xy(S["train_inner"]), *xy(S["dev"]), *xy(S["train"]), feature_names=fnames)
    saved, _, Ls = load_predictions("lgbm", args.split, C)
    L0 = model.predict_logits(F[test.row.values])
    diff = np.abs(L0 - saved.loc[test.index, [f"logit_{c}" for c in C]].values).max()
    print(f"refit reproduces saved clean {args.split} logits: max |diff| = {diff:.2e}")
    assert diff < 1e-6

    resolve(f"results/predictions/{args.prefix}").mkdir(parents=True, exist_ok=True)
    for name in names:
        s = {"name": name, "kind": "clean" if name == "clean" else "other"}
        t0 = time.time()
        Fs = extract_all(cdir / f"{s['name']}.npy", np.arange(len(test)), fs=ccfg["fs"], n_jobs=ccfg["n_jobs"])
        if s["kind"] == "clean":
            same = np.allclose(Fs, F[test.row.values], equal_nan=True, atol=1e-4)
            print(f"  clean features from float16 copy match cached features: {same}")
        L = model.predict_logits(Fs)
        save_predictions(f"{args.prefix}/lgbm_{s['name']}", args.split, test, L, C)
        print(f"  {s['name']:14s} {time.time() - t0:5.1f}s  nan-feature share {np.isnan(Fs).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
