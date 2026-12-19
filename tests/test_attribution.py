import numpy as np
import torch

from ecgcp.eval import attribution as at


def test_ig_completeness_on_linear_model():
    torch.manual_seed(0)
    m = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(24, 3))
    x = torch.randn(4, 12, 2)
    a, gap = at.integrated_gradients(m, x, target=1, n_steps=8, internal_batch_size=8)
    w = m[1].weight[1].detach().numpy().reshape(12, 2)
    assert np.allclose(a, x.numpy() * w, atol=1e-5)                 # IG of a linear map = x * w
    assert gap[:, 0].max() < 1e-4 and gap.shape == (4, 2)


def test_hubert_grid_layout():
    a = np.zeros((1, 2, 6000))
    a[0, 1, 3 * 500 + 7] = 1.0                                       # window 2, lead index 3, sample 7
    g = at.hubert_to_grid(a)
    assert g.shape == (1, 12, 1000) and g[0, 3, 500 + 7] == 1.0 and g.sum() == 1.0


def test_shares_and_beat_profile():
    a = np.zeros((2, 12, 100)); a[:, 6, :] = 1.0; a[:, 0, :] = -1.0
    s = at.lead_shares(a)
    assert np.allclose(s.sum(1), 1) and np.isclose(s[0, 6], 0.5)
    names = ["hr_mean", "V1_r_amp", "I_t_amp", "V1_s_amp"]
    per, glob = at.shap_lead_shares(np.array([[2.0, 1.0, -1.0, 2.0]]), names, ["I", "V1"])
    assert np.allclose(per, [[0.25, 0.75]]) and np.isclose(glob[0], 2 / 6)
    b = np.zeros((1, 12, 100)); b[0, :, 50] = 1
    p = at.beat_profile(b, [np.array([2, 50, 98])], pre=5, post=10)
    assert np.isclose(p[0, 5], 1.0)                                  # only r=50 fits; peak at offset 0


def test_signed_contributions():
    a = np.zeros((1, 12, 10)); a[0, 2, :] = 0.1; a[0, 5, :3] = -1.0
    assert np.allclose(at.lead_contributions(a)[0, [2, 5]], [1.0, -3.0])
    per, glob = at.shap_lead_contributions(np.array([[2.0, 1.0, -1.0, -3.0]]), ["hr_mean", "V1_r", "I_t", "V1_s"], ["I", "V1"])
    assert np.allclose(per, [[-1.0, -2.0]]) and np.isclose(glob[0], 2.0)
    p = at.beat_profile(-np.ones((1, 12, 20)), [np.array([10])], 2, 3, signed=True, normalize=False)
    assert np.allclose(p, -12.0)
