"""Label mapping tests: synthetic cases + checks against the real PTB-XL files (if present)."""
import ast

import numpy as np
import pandas as pd
import pytest

from ecgcp.data.labels import CLASSES, aggregate_superclass, multi_hot

CODE2CLASS = {"NORM": "NORM", "IMI": "MI", "AMI": "MI", "NDT": "STTC",
              "LAFB": "CD", "LVH": "HYP"}


def test_basic_mapping():
    assert aggregate_superclass({"NORM": 100.0, "SR": 0.0}, CODE2CLASS) == ["NORM"]


def test_multilabel_and_dedup():
    out = aggregate_superclass({"IMI": 50.0, "AMI": 100.0, "LVH": 0.0}, CODE2CLASS)
    assert out == ["MI", "HYP"]          # MI once, canonical class order


def test_non_diagnostic_codes_ignored():
    assert aggregate_superclass({"SR": 0.0, "PVC": 100.0}, CODE2CLASS) == []


def test_likelihood_zero_counts_by_default():
    # Official example ignores likelihood; a 0-likelihood diagnostic code still counts.
    assert aggregate_superclass({"NDT": 0.0}, CODE2CLASS) == ["STTC"]
    assert aggregate_superclass({"NDT": 0.0}, CODE2CLASS, min_likelihood=50) == []


def test_multi_hot():
    np.testing.assert_array_equal(multi_hot(["MI", "HYP"]), [0, 1, 0, 0, 1])
    assert multi_hot([]).sum() == 0


def test_real_metadata_matches_official_example(meta, raw_dir):
    """Re-implement the official example_physionet.py logic verbatim and compare."""
    Y = pd.read_csv(raw_dir / "ptbxl_database.csv", index_col="ecg_id")
    Y.scp_codes = Y.scp_codes.apply(ast.literal_eval)
    agg_df = pd.read_csv(raw_dir / "scp_statements.csv", index_col=0)
    agg_df = agg_df[agg_df.diagnostic == 1]

    def aggregate_diagnostic(y_dic):
        return list({agg_df.loc[k].diagnostic_class for k in y_dic if k in agg_df.index})

    official = Y.scp_codes.apply(aggregate_diagnostic)
    for c in CLASSES:
        off = official.apply(lambda s: int(c in s)).reindex(meta.index)
        assert (off.values == meta[c].values).all(), c


def test_known_counts(meta):
    # PTB-XL v1.0.3 has 21,799 records from 18,869 patients (PhysioNet page).
    assert len(meta) == 21799
    assert meta.patient_id.nunique() == 18869
    assert set(meta.sex.unique()) <= {0, 1}
    assert meta.age.max() <= 90 and meta.age.min() >= 0


def test_superclass_totals_match_physionet(meta):
    """Totals published on the PTB-XL v1.0.3 PhysioNet page."""
    expected = {"NORM": 9514, "MI": 5469, "STTC": 5235, "CD": 4898, "HYP": 2649}
    assert {c: int(meta[c].sum()) for c in CLASSES} == expected


def test_sex_coding_matches_published_proportion(meta):
    # PhysioNet: 52% male / 48% female; we decode sex==0 as male.
    assert abs((meta.sex == 0).mean() - 0.52) < 0.01
