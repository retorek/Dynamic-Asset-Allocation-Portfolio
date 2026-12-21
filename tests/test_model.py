"""The risk table is a valid covariance, the torch loss equals the NumPy score, and training survives a NaN loss."""
import numpy as np
import torch

from pipeline.config import load_config
from pipeline.evaluation.metrics import gaussian_nll as numpy_nll
from pipeline.modeling.model import build_model
from pipeline.training.train import fit, gaussian_nll


def test_table_is_valid_and_loss_matches_numpy():
    cfg = load_config()
    torch.manual_seed(0)
    x = torch.randn(3, len(cfg["tickers"]), cfg["lookback"], len(cfg["features"]))
    ewma = torch.eye(len(cfg["tickers"]), dtype=torch.float64).repeat(3, 1, 1) * 2
    full = build_model({**cfg, "model": {**cfg["model"], "kind": "full_table"}}).eval()(x)
    assert torch.linalg.eigvalsh(full).min() > 0
    model = build_model(cfg).eval()                                   # the presented ewma_corrected model
    sigma = model(x, ewma)
    assert torch.allclose(torch.diagonal(sigma, dim1=1, dim2=2), torch.diagonal(ewma, dim1=1, dim2=2))   # starts at EWMA's volatilities
    assert torch.allclose(sigma, sigma.transpose(1, 2)) and torch.linalg.eigvalsh(sigma).min() > 0
    y = torch.randn(3, cfg["horizon"], len(cfg["tickers"]), dtype=torch.float64)
    expected = np.mean([numpy_nll(sigma[k].detach().numpy(), y[k].numpy()) for k in range(3)])
    assert np.isclose(float(gaussian_nll(sigma, y)), expected)


def test_fit_with_nan_validation_keeps_start_weights(tmp_path, monkeypatch):
    import pipeline.training.train as train
    monkeypatch.setattr(train, "train_epoch", lambda *a, **k: 1.0)
    monkeypatch.setattr(train, "evaluate", lambda *a, **k: float("nan"))
    model = torch.nn.Linear(1, 1)
    best, log = fit(model, (None, None), (None, None), {**load_config()["train"], "max_epochs": 20}, 0, tmp_path / "m.pt")
    assert best["epoch"] == 0 and len(log) == load_config()["train"]["patience"]
