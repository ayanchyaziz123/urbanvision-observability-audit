"""UrbanVision model properties on synthetic tensors (software tests, not experiments)."""
import torch

from src.models.urbanvision import UrbanVision, UVConfig


def _batch(T=4, N=6, K=3, D=8, F=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    ei = torch.tensor([[0, 1, 1, 2, 3, 4], [1, 0, 2, 1, 4, 3]])
    return {"tab": torch.randn(T, N, F, generator=g), "chips": torch.randn(T, N, K, D, generator=g),
            "chip_m": torch.ones(T, N, K), "r_img": torch.ones(T, N, 3), "r_tab": torch.ones(T, N, 3),
            "chips_delta": torch.randn(T, N, K, D, generator=g), "has_prev": torch.ones(T, N),
            "y": torch.rand(T, N, generator=g) * 0.5 + 0.2, "y_persist": torch.rand(T, N, generator=g) * 0.5 + 0.2,
            "edge_index": ei}


def test_untrained_model_equals_persistence():
    b = _batch()
    m = UrbanVision(UVConfig(d_tab=5, d_img=8)).eval()
    yhat, _ = m(b)
    assert torch.allclose(yhat, b["y_persist"], atol=1e-6)


def test_no_information_from_future_cutoffs():
    torch.manual_seed(0)
    b = _batch()
    m = UrbanVision(UVConfig(d_tab=5, d_img=8, img_mode="both")).eval()
    torch.nn.init.normal_(m.head[-1].weight)          # make the head non-trivial
    y1, _ = m(b)
    b2 = {k: v.clone() for k, v in b.items()}
    for k in ("tab", "chips", "chips_delta", "y_persist"):
        b2[k][2:] = torch.randn_like(b2[k][2:])       # change cutoffs t >= 2 only
    y2, _ = m(b2)
    assert torch.allclose(y1[:2], y2[:2], atol=1e-6)  # predictions at t < 2 unchanged
    assert not torch.allclose(y1[2:], y2[2:])


def test_missing_images_get_zero_gate():
    b = _batch()
    b["r_img"][..., 0] = 0
    m = UrbanVision(UVConfig(d_tab=5, d_img=8)).eval()
    _, gates = m(b)
    assert torch.all(gates["img"] == 0)


def test_morans_i_detects_clustering_and_conformal_covers():
    import numpy as np
    import pandas as pd
    from src.evaluation.evaluate import conformal, morans_i
    n = 20                                                  # path graph, row-standardised
    W = np.zeros((n, n))
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1
    W /= W.sum(1, keepdims=True)
    i_smooth, p = morans_i(np.arange(n, dtype=float), W, n_perm=199)
    assert i_smooth > 0.5 and p < 0.05
    rng = np.random.default_rng(0)
    rows = [{"nta_code": f"n{i}", "t": t, "borough": "X", "y": 0.3 + e, "yhat": 0.3, "model": "m", "seed": 0,
             "split": f"rolling:{t}"} for t in (2020, 2021) for i, e in enumerate(rng.normal(0, 0.02, 500))]
    cf = conformal(pd.DataFrame(rows), alpha=0.1)
    assert 0.85 < cf["covered"].mean() < 0.95
