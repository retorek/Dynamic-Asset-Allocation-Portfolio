import numpy as np

from pipeline.interface.precompute import min_variance_weights_capped


def test_capped_weights_respect_fund_and_group_limits():
    A = np.random.default_rng(0).normal(size=(60, 8))
    sigma = np.cov(A, rowvar=False) + np.diag([0.01] * 4 + [1.0] * 4)   # the group is very cheap, so both caps bind
    w = min_variance_weights_capped(sigma, 0.20, [0, 1, 2, 3], 0.50)
    assert np.isclose(w.sum(), 1)
    assert w.max() <= 0.20 + 1e-9 and w.min() >= 0
    assert w[:4].sum() <= 0.50 + 1e-9
