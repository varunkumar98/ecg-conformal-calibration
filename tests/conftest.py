import numpy as np
import pandas as pd
import pytest

from ecgcp.utils.common import load_config, resolve

CFG = load_config("configs/data.yaml")
RAW = resolve(CFG["raw_dir"])
PROC = resolve(CFG["processed_dir"])


@pytest.fixture(scope="session")
def raw_dir():
    if not (RAW / "ptbxl_database.csv").exists():
        pytest.skip("PTB-XL not downloaded")
    return RAW


@pytest.fixture(scope="session")
def meta():
    p = PROC / "meta.csv"
    if not p.exists():
        pytest.skip("run scripts/01_preprocess.py first")
    return pd.read_csv(p, index_col="ecg_id")


@pytest.fixture(scope="session")
def X():
    p = PROC / "X100_f16.npy"
    if not p.exists():
        pytest.skip("run scripts/01_preprocess.py first")
    return np.load(p, mmap_mode="r")
