"""The risk table is a valid covariance, the torch loss equals the NumPy score, and training survives a NaN loss."""
import numpy as np
import torch

from pipeline.config import load_config, used_features
from pipeline.evaluation.metrics import gaussian_nll as numpy_nll
from pipeline.modeling.model import build_model
from pipeline.training.train import fit, gaussian_nll, rescale_volatility


def fake_inputs(cfg: dict, batch: int = 3):
    """Random window and positive-definite EWMA tables at each speed."""
    n, s = len(cfg["tickers"]), len(cfg["hint_lambdas"])
    a = torch.randn(batch, s, n, n, dtype=torch.float64)
    return torch.randn(batch, n, cfg["lookback"], len(used_features(cfg))), a @ a.transpose(2, 3) / n + torch.eye(n, dtype=torch.float64)


def test_table_is_valid_and_loss_matches_numpy():
    cfg = load_config()
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    sigma = model(*fake_inputs(cfg))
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


def test_funds_are_interchangeable_and_zero_bias_ignores_correlation_hint():
    cfg = load_config()
    torch.manual_seed(0)
    model = build_model(cfg).double().eval()                  # float64 so rounding stays far below the tolerance
    x, hints = fake_inputs(cfg)
    x = x.double()
    perm = torch.randperm(len(cfg["tickers"]))
    out = model(x, hints)
    assert (out[:, perm][:, :, perm] - model(x[:, perm], hints[:, :, perm][:, :, :, perm])).abs().max() < 1e-8
    other = hints.clone()                                     # same volatilities, different correlations
    n = len(cfg["tickers"])
    d = torch.sqrt(torch.diagonal(hints, dim1=2, dim2=3))
    other = torch.eye(n, dtype=torch.float64) * d.unsqueeze(3) * d.unsqueeze(2)
    assert (model(x, other) - out).abs().max() < 1e-6          # hint bias starts at zero
    model.hint_weights.data.fill_(1.0)
    assert (model(x, other) - model(x, hints)).abs().max() > 1e-6   # and the model can learn to use it


def test_rescale_matches_scaling_the_raw_features():
    used = ["log_ret", "swing_5", "log_vix", "rel_volume"]    # return-like, logged vol, logged vix, unchanged
    mean, std = torch.tensor([0.1, -4.0, 3.0, 0.2]), torch.tensor([2.0, 0.7, 0.4, 0.5])
    raw = torch.tensor([0.5, -3.0, 3.2, 0.9]).expand(2, 3, 5, 4)
    k = torch.tensor([2.0, 0.5], dtype=torch.float64)
    x, hints, y = rescale_volatility((raw - mean) / std, torch.ones(2, 3, 3, 3, dtype=torch.float64),
                                     torch.ones(2, 4, 3, dtype=torch.float64), k, (mean, std), used)
    for e in range(2):
        want = torch.tensor([0.5 * k[e], -3.0 + torch.log(k[e]), 3.2 + torch.log(k[e]), 0.9]).float()
        assert torch.allclose(x[e, 0, 0], (want - mean) / std, atol=1e-5)
    assert torch.allclose(hints[:, 0, 0, 0], k ** 2) and torch.allclose(y[:, 0, 0], k)
