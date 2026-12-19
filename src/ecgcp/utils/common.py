"""Shared helpers: seeding, config loading, device selection, simple run logging."""
from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except ImportError:
        pass


def get_device():
    import torch

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def log_run(name: str, config: dict, metrics: dict, seed: int,
            log_csv: str | Path = "results/runs/runs.csv") -> None:
    """Append one run (config + metrics + seed) to a flat CSV and dump full JSON."""
    log_csv = resolve(log_csv)
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    row = {"timestamp": ts, "run": name, "seed": seed,
           "config": json.dumps(config, sort_keys=True), **metrics}
    write_header = not log_csv.exists()
    with open(log_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()), extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerow(row)
    with open(log_csv.parent / f"{ts.replace(':', '')}_{name}.json", "w") as f:
        json.dump(row | {"config": config}, f, indent=2, default=str)
