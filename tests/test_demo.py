"""Phase 8 demo: cached outputs are consistent with the data and the trust layer's rules."""
import sys

import numpy as np
import pytest

from ecgcp.utils.common import REPO_ROOT

pytestmark = pytest.mark.skipif(not (REPO_ROOT / "data/processed/demo/cache.npz").exists(),
                                reason="run scripts/90_demo_cache.py first")


@pytest.fixture(scope="module")
def demo():
    sys.path.insert(0, str(REPO_ROOT / "app/demo"))
    from core import Demo
    return Demo()


def test_signals_and_labels_match_source(demo):
    X = np.load(REPO_ROOT / "data/processed/X100_f16.npy", mmap_mode="r")
    for i in (0, 777, len(demo.ecg_ids) - 1):
        assert np.array_equal(demo.signal("clean", i), X[demo.rows[i]].astype(np.float32))


def test_guard_fires_only_on_flat_leads(demo):
    assert not demo.z["abstain/clean"].any()
    for s in demo.settings:
        if s.startswith("zero_"):
            assert demo.z[f"abstain/{s}"].all()
    e = int(demo.ecg_ids[0])
    v = demo.view(e, "zero_V1", "resnet1d", trust=True)
    assert v.rerecord and v.flat_leads == ["V1"]
    assert not demo.view(e, "zero_V1", "resnet1d", trust=False).rerecord


def test_attributions_attach_to_the_right_record(demo):
    p = demo.pairs.iloc[0]
    v = demo.view(int(p.ecg_id), "clean", "resnet1d", trust=True, explain=p["class"])
    assert v.explained_class == p["class"] and v.attribution.shape == (12, 1000)
    i = demo.pos[int(p.ecg_id)]
    assert demo.rows[i] == p.row
    # probabilities are a temperature-scaled sigmoid of the cached logits (T > 0 keeps the sign)
    L = demo.z["resnet1d/clean/logit"][i]
    assert np.all((v.probs > 0) & (v.probs < 1)) and np.array_equal(L > 0, v.probs > 0.5)
