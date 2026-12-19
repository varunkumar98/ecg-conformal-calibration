"""Split tests: official folds, patient-level disjointness, memmap alignment."""
import numpy as np
import wfdb


def test_folds_cover_1_to_10(meta):
    assert sorted(meta.strat_fold.unique()) == list(range(1, 11))
    assert set(meta.split.unique()) == {"train", "val", "test"}


def test_patient_disjoint_across_splits(meta):
    """No patient may appear in more than one of train / val / test."""
    per_patient = meta.groupby("patient_id").split.nunique()
    assert (per_patient == 1).all(), per_patient[per_patient > 1].head()


def test_patient_disjoint_across_folds(meta):
    assert (meta.groupby("patient_id").strat_fold.nunique() == 1).all()


def test_split_fold_mapping(meta):
    assert (meta.loc[meta.split == "test", "strat_fold"] == 10).all()
    assert (meta.loc[meta.split == "val", "strat_fold"] == 9).all()
    assert meta.loc[meta.split == "train", "strat_fold"].between(1, 8).all()


def test_memmap_shape_dtype(X, meta):
    assert X.shape == (len(meta), 12, 1000)
    assert X.dtype == np.float16
    assert (meta.row.values == np.arange(len(meta))).all()


def test_memmap_matches_wfdb(X, meta, raw_dir):
    """Random rows of the memmap must equal a fresh wfdb read (to float16 precision)."""
    rng = np.random.default_rng(0)
    for i in rng.choice(len(meta), size=25, replace=False):
        sig, _ = wfdb.rdsamp(str(raw_dir / meta.filename_lr.iloc[i]))
        np.testing.assert_allclose(X[i].astype(np.float32), sig.T, atol=5e-3, rtol=1e-3)
