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


def test_subset_keeps_every_explained_ecg_and_every_class(demo):
    from core import select_subset
    ex = list(dict.fromkeys(int(e) for e in demo.pairs.ecg_id))
    pos = select_subset(demo.ecg_ids, demo.z["Y"], ex)
    ids = set(int(demo.ecg_ids[i]) for i in pos)
    assert set(ex) <= ids and len(pos) == len(set(pos.tolist()))
    assert demo.z["Y"][pos].sum(0).min() >= 40
    assert np.array_equal(pos, select_subset(demo.ecg_ids, demo.z["Y"], ex))      # deterministic


EXPLORER = REPO_ROOT / "data/processed/demo/explorer"


@pytest.mark.skipif(not (EXPLORER / "index.json").exists(), reason="run scripts/93_explorer_data.py first")
def test_case_explorer_data_matches_the_demo(demo):
    import json
    X = json.loads((EXPLORER / "index.json").read_text())
    for j in range(0, len(X["ecg"]), 37):
        e = X["ecg"][j]
        sig = np.fromfile(EXPLORER / "sig" / f"{e}.bin", "<i2").reshape(len(X["stored"]), 12, X["samples"]) / 1000
        assert np.abs(sig[0] - demo.signal("clean", demo.pos[e])).max() <= 5e-4 + 1e-9   # 1 microvolt quantisation
        for m in X["models"]:
            for s in ("clean", "noise_snr0", "zero_V1"):
                for t in (True, False):
                    v = demo.view(e, s, m, t)
                    a = [int(c) for c in X["answer"][m][s]["trust" if t else "std"][5 * j:5 * j + 5]]
                    assert a == [int(x) for x in v.answers]
                    assert np.allclose(np.array(X["prob"][m][s][5 * j:5 * j + 5]) / 1e4, v.probs, atol=6e-5)
                    assert (t and X["rerecord"][s][j] == "1") == v.rerecord
