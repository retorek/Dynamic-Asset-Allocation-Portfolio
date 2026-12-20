"""Step 4 (v2) — EWMA risk tables at three speeds per day, the model's starting guess; each uses returns dated <= t only."""
import json

import numpy as np
import pandas as pd

from pipeline.config import clean_dir, load_config, results_dir
from pipeline.data.examples import load_feature_dates
from pipeline.modeling.baselines import ewma_covs


def build_hints(R: np.ndarray, lambdas: list[float], init_days: int) -> np.ndarray:
    """(days, speeds, N, N) float64; rows before the init window are NaN and never used by an example."""
    return np.stack([ewma_covs(R, lam, init_days) for lam in lambdas], axis=1)


def hint_checks(hints: np.ndarray, R: np.ndarray, dates: pd.DatetimeIndex, cfg: dict, n_features: int) -> dict:
    """Symmetry, positive definiteness, alignment, look-ahead spot check, and how the speeds differ."""
    L, lambdas = cfg["lookback"], cfg["hint_lambdas"]
    ok = hints[L - 1:]
    t = len(dates) // 2
    again = build_hints(R[: t + 1], lambdas, L)[t]
    first_year = (dates >= dates[L - 1]) & (dates < dates[L - 1] + pd.DateOffset(years=1))
    diff = np.linalg.norm(hints[first_year, 2] - hints[first_year, 1], axis=(1, 2)) / np.linalg.norm(hints[first_year, 1], axis=(1, 2))

    def mean_vol(mask) -> list[float]:
        return np.sqrt(np.diagonal(hints[mask], axis1=2, axis2=3)).mean(axis=(0, 2)).round(4).tolist()

    return {"shape": list(hints.shape), "rows_match_features": hints.shape[0] == n_features,
            "dtype": str(hints.dtype), "nan_rows": int(np.isnan(hints).any(axis=(1, 2, 3)).sum()),
            "max_asymmetry": float(np.abs(ok - ok.transpose(0, 1, 3, 2)).max()),
            "min_eigenvalue": float(np.linalg.eigvalsh(ok).min()),
            "no_look_ahead_spot_check": bool(np.array_equal(again, hints[t])),
            "slow_vs_medium_relative_frobenius_first_year": {"mean": float(diff.mean()), "max": float(diff.max())},
            "mean_daily_vol_pct_2008 (fast, medium, slow)": mean_vol(dates.year == 2008),
            "mean_daily_vol_pct_2016_2019 (fast, medium, slow)": mean_vol((dates.year >= 2016) & (dates.year <= 2019))}


def main() -> None:
    cfg = load_config()
    R = np.load(clean_dir() / "returns_pct.npy")
    dates = load_feature_dates()
    hints = build_hints(R, cfg["hint_lambdas"], cfg["lookback"])
    np.save(clean_dir() / "hints.npy", hints)
    n_features = np.load(clean_dir() / "features.npy", mmap_mode="r").shape[0]
    checks = hint_checks(hints, R, dates, cfg, n_features)
    (results_dir() / "hint_checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
