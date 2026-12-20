import torch
import copy, io, math, time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
import yfinance as yf
from arch import arch_model
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
from torch import nn
from torch.nn import functional as F

# ---------- settings (same values as config.yaml) ----------
TICKERS = ["SPY", "IWM", "QQQ", "XLK", "XLF", "XLE", "XLV", "XLU", "XLP", "TLT",
           "IEF", "LQD", "HYG", "GLD", "SLV", "USO", "DBA", "VNQ", "EFA", "EEM"]
VIX, IRX = "^VIX", "^IRX"
START, END = "2007-04-11", "2026-10-31"          # END is exclusive in yfinance
LOOKBACK, HORIZON = 63, 21
TRAIN_END, VAL_END = "2015-12-31", "2019-12-31"
FEATURES = ["log_ret", "abs_ret", "swing_5", "swing_21", "swing_63", "ewma_swing", "ret_21",
            "rel_volume", "log_vix", "vix_change_21", "hl_range"]
LOG_FEATURES = ["swing_5", "swing_21", "swing_63", "ewma_swing", "hl_range"]
EWMA_FEATURE_LAMBDA, EWMA_BASELINE_LAMBDAS = 0.94, [0.94, 0.97]
LOG_FLOOR, EXTREME_MOVE, TRADING_COST, DM_LAGS, YEAR, SEED = 1e-8, 0.25, 0.0, 20, 252, 42
MODEL = dict(width=64, heads=4, time_layers=2, relation_layers=1, feed_forward=128, profile_size=8, dropout=0.1,
             init_swing=1.0)   # init_swing: typical daily fund volatility in %, where the model starts
TRAIN = dict(lr=1e-3, weight_decay=0.01, batch_size=64, max_epochs=100, patience=10, warmup_steps=100, grad_clip=1.0)
SEEDS = [SEED, SEED + 1, SEED + 2]                      # one model per seed; the first one is "the" Transformer below

# ---------- where files go ----------
try:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path("/content/drive/MyDrive/dynamic_asset_allocation")
except ImportError:                              # running outside Colab
    ROOT = Path("dynamic_asset_allocation")
RAW = ROOT / "raw"
RAW.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(SEED)
print("device:", DEVICE, "| files in", ROOT)

def close_of(ticker: str) -> pd.Series:
    """VIX and IRX are indices: only the close is meaningful."""
    c = yf.download(ticker, start=START, end=END, auto_adjust=False, progress=False)["Close"]
    return (c[ticker] if isinstance(c, pd.DataFrame) else c).rename(ticker)


if not (RAW / "funds.parquet").exists():
    yf.download(TICKERS, start=START, end=END, auto_adjust=False, progress=False).to_parquet(RAW / "funds.parquet")
    close_of(VIX).to_frame().to_parquet(RAW / "vix.parquet")
    close_of(IRX).to_frame().to_parquet(RAW / "irx.parquet")

funds = pd.read_parquet(RAW / "funds.parquet").loc[:END]          # test period sealed here
vix = pd.read_parquet(RAW / "vix.parquet").iloc[:, 0].loc[:END]
irx = pd.read_parquet(RAW / "irx.parquet").iloc[:, 0].loc[:END]
print(funds.index.min().date(), "to", funds.index.max().date(), "|", len(funds), "rows")

# 7 IWM volume errors confirmed by Stooq (results/volume_corrections.csv); each must match the raw value it replaces
CORRECTIONS = pd.read_csv(io.StringIO('''fund,date,field,old_value,new_value
IWM,2008-03-25,Volume,50600,71304710
IWM,2008-03-28,Volume,228800,48865411
IWM,2008-04-04,Volume,159400,61538417
IWM,2008-04-22,Volume,68800,81496795
IWM,2008-04-24,Volume,230600,83226701
IWM,2008-07-03,Volume,166200,73352803
IWM,2019-07-30,Volume,1200,20742799'''))


def align_to_calendar(s: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Put VIX/IRX on the fund calendar using only the latest value known on each day."""
    valid = s.dropna()
    out = valid.reindex(valid.index.union(calendar)).ffill().reindex(calendar)
    if out.isna().any():
        raise ValueError(f"{s.name}: no earlier value to carry forward on {out.index[out.isna()][0].date()}")
    return out


SAVED = ["Adj Close", "High", "Low", "Volume"]
wide = funds[pd.MultiIndex.from_product([SAVED, TICKERS])]
wide = wide.reindex(wide.index[wide["Adj Close"].notna().any(axis=1)])      # a day counts if any fund traded

for row in CORRECTIONS.itertuples(index=False):
    col = (row.field, row.fund)
    if wide.at[pd.Timestamp(row.date), col] != row.old_value:
        raise ValueError(f"correction {row.fund} {row.date}: raw {wide.at[pd.Timestamp(row.date), col]} != {row.old_value}")
    wide.at[pd.Timestamp(row.date), col] = row.new_value

wide = wide.ffill(limit=2)
still_missing = wide.isna().any(axis=1)
print("dates dropped (gap longer than 2 days):", int(still_missing.sum()))
wide = wide.loc[~still_missing]
vix, irx = align_to_calendar(vix, wide.index), align_to_calendar(irx, wide.index)

adj = wide["Adj Close"]
print("moves above", EXTREME_MOVE, "(kept):", int((adj.pct_change(fill_method=None).abs() > EXTREME_MOVE).sum().sum()))

log_ret = np.log(adj).diff()
log_vix = np.log(vix)
spread_to_funds = lambda s: pd.DataFrame(np.repeat(s.to_numpy()[:, None], len(TICKERS), axis=1), index=adj.index, columns=TICKERS)
volume = wide["Volume"]

feature_tables = {
    "log_ret": log_ret,
    "abs_ret": log_ret.abs(),
    "swing_5": log_ret.rolling(5).std(),
    "swing_21": log_ret.rolling(21).std(),
    "swing_63": log_ret.rolling(63).std(),
    "ewma_swing": np.sqrt((log_ret ** 2).ewm(alpha=1 - EWMA_FEATURE_LAMBDA, adjust=False).mean()),
    "ret_21": log_ret.rolling(21).sum(),
    "rel_volume": np.log(volume) - np.log(volume.rolling(63).mean()),
    "log_vix": spread_to_funds(log_vix),
    "vix_change_21": spread_to_funds(log_vix - log_vix.shift(21)),
    "hl_range": np.log(wide["High"] / wide["Low"]),
}
features = np.stack([feature_tables[n].to_numpy(float) for n in FEATURES], axis=-1)      # (days, N, F)
first = int(np.argmax(~np.isnan(features).any(axis=(1, 2))))                              # drop warm-up rows
features, dates = features[first:], adj.index[first:]
assert np.isfinite(features).all(), "non-finite feature after warm-up (e.g. zero volume)"
R = (adj.pct_change(fill_method=None) * 100).iloc[first:].to_numpy(np.float64)           # (days, N) labels
assert np.isfinite(R).all()
print("features", features.shape, dates[0].date(), "to", dates[-1].date())

t_idx = np.arange(LOOKBACK - 1, len(dates) - HORIZON)                    # index i of every usable day t
label_end = dates[t_idx + HORIZON]
split = np.select([label_end <= TRAIN_END, dates[t_idx] <= TRAIN_END, label_end <= VAL_END, dates[t_idx] > VAL_END], ["train", "gap", "validation", "test"], "gap")
idx_train, idx_val, idx_test = (t_idx[split == s] for s in ("train", "validation", "test"))
assert len(idx_val) == 985   # the same validation set the models were tuned on
print({s: int((split == s).sum()) for s in ["train", "validation", "test", "gap"]})

logged = features.copy()
for name in LOG_FEATURES:
    j = FEATURES.index(name)
    logged[..., j] = np.log(np.maximum(logged[..., j], LOG_FLOOR))
fit_rows = logged[dates <= TRAIN_END].reshape(-1, len(FEATURES))
X = (logged - fit_rows.mean(axis=0)) / fit_rows.std(axis=0)             # one mean/std per feature, pooled over funds


def window(i: int) -> np.ndarray:
    """The L days ending at t, per fund: (N, L, F)."""
    return X[i - LOOKBACK + 1: i + 1].transpose(1, 0, 2)


def labels(i: int) -> np.ndarray:
    """Simple % returns of days t+1 .. t+H: (H, N)."""
    return R[i + 1: i + 1 + HORIZON]


idx_all = np.concatenate([idx_train, idx_val, idx_test])                           # row order of every forecast array below

def gaussian_nll(sigma: np.ndarray, Y: np.ndarray) -> float:
    """How unlikely next month's daily returns are under the forecast; rewards right size AND right shape."""
    sign, logdet = np.linalg.slogdet(sigma)
    if sign != 1:
        raise ValueError("forecast covariance is not positive definite")
    quad = np.einsum("hn,nh->h", Y, np.linalg.solve(sigma, Y.T))
    return float(np.mean(0.5 * (logdet + quad + sigma.shape[0] * np.log(2 * np.pi))))


def frobenius_gap(sigma: np.ndarray, Y: np.ndarray) -> float:
    """Distance to the realized average outer product."""
    return float(np.linalg.norm(sigma - Y.T @ Y / len(Y), "fro"))


def ewma_covs(lam: float) -> np.ndarray:
    """RiskMetrics: recent days weigh more. One matrix per day, NaN before the first LOOKBACK days."""
    T, N = R.shape
    out = np.full((T, N, N), np.nan)
    S = np.cov(R[:LOOKBACK], rowvar=False)
    out[LOOKBACK - 1] = S
    for t in range(LOOKBACK, T):
        S = lam * S + (1 - lam) * np.outer(R[t], R[t])
        out[t] = S
    return out


def garch_filter(train: np.ndarray):
    """Per fund GARCH(1,1) fitted on training days, then run over all days with those fixed parameters."""
    eps, sig, params = np.empty_like(R), np.empty_like(R), []
    for j in range(R.shape[1]):
        p = arch_model(R[train, j], mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off").params
        fixed = arch_model(R[:, j], mean="Constant", vol="GARCH", p=1, q=1).fix(p.to_numpy())
        eps[:, j], sig[:, j] = fixed.resid, fixed.conditional_volatility
        params.append(p.to_numpy())
    return eps, sig, pd.DataFrame(params, columns=["mu", "omega", "alpha", "beta"])


def monthly_variance(eps, sig, params) -> np.ndarray:
    """Average GARCH variance over days t+1..t+H, in a form that stays finite when alpha + beta = 1 (HYG)."""
    w, a, b = (params[c].to_numpy() for c in ["omega", "alpha", "beta"])
    next_var = w + a * eps ** 2 + b * sig ** 2
    powers = (a + b)[None, :] ** np.arange(HORIZON)[:, None]
    geometric = np.cumsum(powers, axis=0) - powers
    return w * geometric.mean(axis=0) + powers.mean(axis=0) * next_var


def to_correlation(Q: np.ndarray) -> np.ndarray:
    d = 1 / np.sqrt(np.diag(Q))
    return Q * np.outer(d, d)


def dcc_nll(ab, z, Qbar) -> float:
    """Correlation part of the DCC likelihood."""
    a, b = ab
    Q, total = Qbar.copy(), 0.0
    for t in range(1, len(z)):
        Q = (1 - a - b) * Qbar + a * np.outer(z[t - 1], z[t - 1]) + b * Q
        Rt = to_correlation(Q)
        sign, logdet = np.linalg.slogdet(Rt)
        if sign <= 0:
            return 1e12
        total += logdet + z[t] @ np.linalg.solve(Rt, z[t])
    return 0.5 * total


def dcc_garch_forecasts() -> np.ndarray:
    """Sigma_t = D R_{t+1} D; the one-step correlation is used for the whole month (simplification)."""
    train = np.asarray(dates <= TRAIN_END)
    eps, sig, params = garch_filter(train)
    z = eps / sig
    Qbar = np.corrcoef(z[train], rowvar=False)
    res = minimize(dcc_nll, x0=np.array([0.02, 0.95]), args=(z[train], Qbar), method="SLSQP", bounds=[(0, 1), (0, 1)],
                   constraints=[{"type": "ineq", "fun": lambda x: 1 - 1e-6 - x[0] - x[1]}])
    a, b = res.x
    print(f"DCC a={a:.4f} b={b:.4f} a+b={a + b:.4f}")
    corr, Q = np.empty((len(z), z.shape[1], z.shape[1])), Qbar.copy()
    for t in range(len(z)):
        Q = (1 - a - b) * Qbar + a * np.outer(z[t], z[t]) + b * Q
        corr[t] = to_correlation(Q)
    D = np.sqrt(monthly_variance(eps, sig, params))
    sigmas = corr * D[:, :, None] * D[:, None, :]
    return (sigmas + sigmas.transpose(0, 2, 1)) / 2


forecasts = {
    "historical": np.stack([np.cov(R[i - LOOKBACK + 1: i + 1], rowvar=False) for i in idx_all]),
    "ledoit_wolf": np.stack([LedoitWolf().fit(R[i - LOOKBACK + 1: i + 1]).covariance_ for i in idx_all]),
    "dcc_garch": dcc_garch_forecasts()[idx_all],
}
ewma = {lam: ewma_covs(lam)[idx_all] for lam in EWMA_BASELINE_LAMBDAS}
train_nll = {lam: np.mean([gaussian_nll(ewma[lam][k], labels(i)) for k, i in enumerate(idx_train)]) for lam in ewma}
best_lam = min(train_nll, key=train_nll.get)                              # the better lambda on training NLL
forecasts["ewma"] = ewma[best_lam]
print("EWMA training NLL:", {k: round(v, 3) for k, v in train_nll.items()}, "-> lambda", best_lam)

def position_pattern(length: int, width: int) -> torch.Tensor:
    """Fixed sine/cosine pattern that tells the model how many days ago each day was."""
    days_ago = torch.arange(length - 1, -1, -1, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
    pattern = torch.zeros(length, width)
    pattern[:, 0::2] = torch.sin(days_ago * freq)
    pattern[:, 1::2] = torch.cos(days_ago * freq)
    return pattern


def encoder(width, heads, layers, feed_forward, dropout) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(width, heads, feed_forward, dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


def build_table(swing_raw, profile, noise_raw) -> torch.Tensor:
    """Sigma = diag(swing) C diag(swing), C from B Bt + diag(noise): symmetric and invertible whatever the heads say."""
    swing = F.softplus(swing_raw.squeeze(-1).double())
    noise = F.softplus(noise_raw.squeeze(-1).double())
    b = profile.double()
    shared = b @ b.transpose(1, 2) + torch.diag_embed(noise)
    d = torch.sqrt(torch.diagonal(shared, dim1=1, dim2=2))
    corr = shared / (d.unsqueeze(2) * d.unsqueeze(1))
    return swing.unsqueeze(2) * corr * swing.unsqueeze(1)


class RiskTableModel(nn.Module):
    """Time reader (per fund) -> relationship reader (across funds) -> table builder."""

    def __init__(self, n_funds, n_features, lookback, width, heads, time_layers, relation_layers,
                 feed_forward, profile_size, dropout, init_swing):
        super().__init__()
        self.project = nn.Linear(n_features, width)
        self.fund_identity = nn.Embedding(n_funds, width)
        nn.init.normal_(self.fund_identity.weight, std=0.02)
        self.register_buffer("position", position_pattern(lookback, width), persistent=False)
        self.time_reader = encoder(width, heads, time_layers, feed_forward, dropout)
        self.relation_reader = encoder(width, heads, relation_layers, feed_forward, dropout)
        self.swing_head = nn.Linear(width, 1)
        self.direction_head = nn.Linear(width, profile_size)
        self.noise_head = nn.Linear(width, 1)
        nn.init.zeros_(self.swing_head.weight)
        nn.init.constant_(self.swing_head.bias, math.log(math.expm1(init_swing)))   # softplus(bias) = init_swing

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, N, L, F) -> risk table (B, N, N), float64."""
        b, n, length, _ = x.shape
        h = self.project(x) + self.position + self.fund_identity.weight[None, :, None, :]
        h = self.time_reader(h.reshape(b * n, length, -1))[:, -1].reshape(b, n, -1)   # latest day: one summary per fund
        h = self.relation_reader(h)
        return build_table(self.swing_head(h), self.direction_head(h), self.noise_head(h))


def new_model(seed: int) -> RiskTableModel:
    torch.manual_seed(seed)
    return RiskTableModel(len(TICKERS), len(FEATURES), LOOKBACK, **MODEL).to(DEVICE)


print(f"{sum(p.numel() for p in new_model(SEED).parameters()):,} learned numbers")

# ===================== frozen one-shot test evaluation =====================
import json, warnings
warnings.filterwarnings("ignore")
OUTD = ROOT / "test_results"
OUTD.mkdir(exist_ok=True)
N = R.shape[1]
nt, n_va, n_te = len(idx_train), len(idx_val), len(idx_test)
print(f"rows: train {nt}, validation {n_va}, test {n_te} | test days {dates[idx_test[0]].date()} to {dates[idx_test[-1]].date()}", flush=True)

MODEL.update(dropout=0.25, width=32, feed_forward=64)
class EwmaCorrected(RiskTableModel):
    """Sigma = diag(s) [(1-g) C_ewma + g C_model] diag(s), s = EWMA volatility * exp(learned correction)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        nn.init.zeros_(self.swing_head.weight)
        nn.init.zeros_(self.swing_head.bias)                # start exactly at the EWMA volatilities
        self.gate = nn.Parameter(torch.tensor(-2.0))        # sigmoid(-2) = 0.12 weight on the learned correlation at the start

    def forward(self, x, ewma):
        b, n, length, _ = x.shape
        h = self.project(x) + self.position + self.fund_identity.weight[None, :, None, :]
        h = self.time_reader(h.reshape(b * n, length, -1))[:, -1].reshape(b, n, -1)
        h = self.relation_reader(h)
        s_e = torch.sqrt(torch.diagonal(ewma, dim1=1, dim2=2))
        corr_e = ewma / (s_e.unsqueeze(2) * s_e.unsqueeze(1))
        prof = self.direction_head(h).double()
        noise = F.softplus(self.noise_head(h).squeeze(-1).double())
        shared = prof @ prof.transpose(1, 2) + torch.diag_embed(noise)
        d = torch.sqrt(torch.diagonal(shared, dim1=1, dim2=2))
        corr_m = shared / (d.unsqueeze(2) * d.unsqueeze(1))
        g = torch.sigmoid(self.gate)
        s = s_e * torch.exp(self.swing_head(h).squeeze(-1).double())
        return s.unsqueeze(2) * ((1 - g) * corr_e + g * corr_m) * s.unsqueeze(1)




x_ev = torch.tensor(np.stack([window(i) for i in idx_all[nt:]]), dtype=torch.float32, device=DEVICE)
e_ev = torch.tensor(forecasts["ewma"][nt:], dtype=torch.float64, device=DEVICE)
SEEDS3 = (42, 43, 44)
EXPECTED_VAL = {"tf_full_s42": 14.163, "tf_full_s43": 14.053, "tf_full_s44": 14.161,
                "tf_corr_s42": 13.338, "tf_corr_s43": 13.319, "tf_corr_s44": 13.314}
for sd in SEEDS3:
    for kind in ("full", "corr"):
        if kind == "full":
            m = new_model(sd)
            path = ROOT / f"runs/combo_s{sd}/best.pt"
        else:
            torch.manual_seed(sd)
            m = EwmaCorrected(len(TICKERS), len(FEATURES), LOOKBACK, **MODEL).to(DEVICE)
            path = ROOT / f"runs/gate50_s{sd}/best.pt"
        m.load_state_dict(torch.load(path, map_location=DEVICE))
        m.eval()
        with torch.no_grad():
            out = [m(x_ev[s:s + 64]) if kind == "full" else m(x_ev[s:s + 64], e_ev[s:s + 64]) for s in range(0, len(x_ev), 64)]
        full = np.full((len(idx_all), N, N), np.nan)
        full[nt:] = torch.cat(out).cpu().numpy()
        forecasts[f"tf_{kind}_s{sd}"] = full

# guard: the validation scores must reproduce the numbers the models were tuned with, before any test number is read
val_rows, te_rows = np.arange(nt, nt + n_va), np.arange(nt + n_va, len(idx_all))
for name, want in EXPECTED_VAL.items():
    got = float(np.mean([gaussian_nll(forecasts[name][r], labels(idx_all[r])) for r in val_rows]))
    print(f"validation check {name}: {got:.3f} (expected {want:.3f})", flush=True)
    assert abs(got - want) < 0.02, f"{name} does not reproduce its validation score"
print("validation reproduced -> reading the test period", flush=True)

BASE = ["historical", "ewma", "ledoit_wolf", "dcc_garch"]
TFS = [f"tf_{k}_s{sd}" for k in ("full", "corr") for sd in SEEDS3]
ALL = BASE + TFS
SUMM = BASE + ["tf_full", "tf_corr"]                                   # transformer variants = mean over the 3 seeds
rows = te_rows
nll = {m: np.array([gaussian_nll(forecasts[m][r], labels(idx_all[r])) for r in rows]) for m in ALL}
fro = {m: np.array([frobenius_gap(forecasts[m][r], labels(idx_all[r])) for r in rows]) for m in ALL}
w_eq = np.full(N, 1 / N)
pred_eq = {m: np.array([np.sqrt(w_eq @ forecasts[m][r] @ w_eq) for r in rows]) for m in ALL}
real_eq = np.array([np.sqrt(np.mean((labels(idx_all[r]) @ w_eq) ** 2)) for r in rows])
for d in (nll, fro, pred_eq):
    for k in ("full", "corr"):
        d[f"tf_{k}"] = np.mean([d[f"tf_{k}_s{sd}"] for sd in SEEDS3], axis=0)

# ---- 1. forecast scores and Diebold-Mariano
def dm(a, b):
    d = a - b
    fit = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": DM_LAGS})
    return d.mean(), fit.tvalues[0], fit.pvalues[0]

scores = pd.DataFrame({"mean_nll": {m: nll[m].mean() for m in SUMM + TFS}, "mean_frobenius": {m: fro[m].mean() for m in SUMM + TFS}})
scores.to_csv(OUTD / "forecast_scores.csv")
print(scores.sort_values("mean_nll").round(3), flush=True)
dm_rows = []
for loss_name, L in (("nll", nll), ("frobenius", fro)):
    for m in ["tf_corr", "tf_full"] + TFS + ["ewma", "historical", "ledoit_wolf"]:
        for ref in ("dcc_garch", "ewma"):
            if m != ref:
                md, t, p = dm(L[m], L[ref])
                dm_rows.append({"loss": loss_name, "model": m, "vs": ref, "mean_diff": md, "t": t, "p": p})
dmt = pd.DataFrame(dm_rows)
dmt.to_csv(OUTD / "dm_tests.csv", index=False)
print(dmt[dmt.model.isin(["tf_corr", "tf_full"])].round(4).to_string(index=False), flush=True)

# ---- 2. scenarios: VIX level on day t, and calendar year
vix_t = vix.reindex(dates).to_numpy()[idx_all[rows]]
regime = np.select([vix_t < 20, vix_t <= 30], ["calm (VIX<20)", "elevated (20-30)"], "crisis (VIX>30)")
year = dates[idx_all[rows]].year.to_numpy()

def scenario_table(labels_arr):
    out = []
    for g in sorted(set(labels_arr)):
        mk = labels_arr == g
        for m in SUMM:
            ratio = np.exp(np.mean(np.log(real_eq[mk] / pred_eq[m][mk])))      # >1 = risk underestimated
            out.append({"scenario": g, "days": int(mk.sum()), "method": m, "mean_nll": nll[m][mk].mean(),
                        "mean_frobenius": fro[m][mk].mean(), "realized_over_predicted_vol": ratio,
                        "share_underestimated": float(np.mean(real_eq[mk] > pred_eq[m][mk]))})
    return pd.DataFrame(out)

sc_vix, sc_year = scenario_table(regime), scenario_table(year)
sc_vix.to_csv(OUTD / "scenario_vix.csv", index=False)
sc_year.to_csv(OUTD / "scenario_year.csv", index=False)
print(sc_vix.pivot(index="scenario", columns="method", values="mean_nll").round(2).to_string(), flush=True)
print(sc_vix.pivot(index="scenario", columns="method", values="realized_over_predicted_vol").round(2).to_string(), flush=True)

# ---- 3. backtest
def min_variance_weights(sigma: np.ndarray) -> np.ndarray:
    n = len(sigma)
    res = minimize(lambda w: w @ sigma @ w, np.full(n, 1 / n), jac=lambda w: 2 * sigma @ w, method="SLSQP",
                   bounds=[(0, 1)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"ftol": 1e-12, "maxiter": 1000})
    if not res.success:
        raise RuntimeError(f"min-variance optimization failed: {res.message}")
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def run_backtest(targets: np.ndarray, rebalance_idx: np.ndarray):
    """Buy and hold between rebalancing days; weights drift. Cost is charged on the first day of each holding period."""
    held, daily, days, turnovers = np.zeros(R.shape[1]), [], [], []
    for target, i in zip(targets, rebalance_idx):
        turnover = float(np.abs(target - held).sum())
        w = target.copy()
        for d in range(i + 1, i + 1 + HORIZON):
            daily.append(float(w @ R[d]) - (TRADING_COST * turnover * 100 if d == i + 1 else 0.0))
            days.append(d)
            w = w * (1 + R[d] / 100)
            w = w / w.sum()
        held = w
        turnovers.append(turnover)
    return np.array(daily), np.array(days), np.array(turnovers)



first_day = np.flatnonzero(dates > VAL_END)[0]
reb = np.arange(first_day, len(dates) - HORIZON, HORIZON)
row_of = {i: k for k, i in enumerate(idx_all)}
rf_daily = irx.reindex(dates).to_numpy() / YEAR
weights = {m: np.stack([min_variance_weights(forecasts[m][row_of[i]]) for i in reb]) for m in ALL}
weights["equal_weight"] = np.full((len(reb), N), 1 / N)
reb_vix = vix.reindex(dates).to_numpy()[reb]
reb_regime = np.select([reb_vix < 20, reb_vix <= 30], ["calm (VIX<20)", "elevated (20-30)"], "crisis (VIX>30)")

daily, runs_bt, hp = {}, [], {}
for name, W in weights.items():
    r, days, turn = run_backtest(W, reb)
    s = pd.Series(r, index=dates[days])
    daily[name] = s
    excess = s - rf_daily[days]
    wealth = (1 + s / 100).cumprod()
    dd = wealth / wealth.cummax() - 1
    per = r.reshape(len(reb), HORIZON)
    real_vol = np.sqrt((per ** 2).mean(axis=1))
    if name == "equal_weight":
        pred_vol = np.full(len(reb), np.nan)
    else:
        pred_vol = np.array([np.sqrt(w @ forecasts[name][row_of[i]] @ w) for w, i in zip(W, reb)])
    hp[name] = pd.DataFrame({"date": dates[reb], "regime": reb_regime, "pred_vol": pred_vol, "real_vol": real_vol,
                             "period_return": ((1 + per / 100).prod(axis=1) - 1) * 100})
    runs_bt.append({"method": name, "ann_vol_pct": s.std() * np.sqrt(YEAR), "ann_return_pct": s.mean() * YEAR,
                    "sharpe": excess.mean() / excess.std() * np.sqrt(YEAR), "max_drawdown_pct": dd.min() * 100,
                    "drawdown_trough": str(dd.idxmin().date()), "worst_month_pct": hp[name].period_return.min(),
                    "mean_turnover": turn[1:].mean(), "largest_weight": W.max(), "mean_largest_weight": W.max(axis=1).mean(),
                    "share_over_50pct_one_fund": float((W.max(axis=1) > 0.5).mean()),
                    "mean_effective_funds": float(np.mean(1 / (W ** 2).sum(axis=1))),
                    "realized_over_predicted_vol": float(np.exp(np.nanmean(np.log(hp[name].real_vol / hp[name].pred_vol)))) if name != "equal_weight" else np.nan})
    pd.DataFrame(W, columns=TICKERS, index=dates[reb]).to_csv(OUTD / f"weights_{name}.csv")
bt_runs = pd.DataFrame(runs_bt).set_index("method")
bt_runs.to_csv(OUTD / "backtest_per_run.csv")
num = bt_runs.drop(columns="drawdown_trough")
agg = {m: num.loc[m] for m in BASE + ["equal_weight"]}
for k in ("full", "corr"):
    agg[f"tf_{k}"] = num.loc[[f"tf_{k}_s{sd}" for sd in SEEDS3]].mean()
bt_sum = pd.DataFrame(agg).T
bt_sum.to_csv(OUTD / "backtest_summary.csv")
print(bt_sum.round(3).to_string(), flush=True)
print(bt_runs.loc[TFS, ["ann_vol_pct", "sharpe", "max_drawdown_pct", "largest_weight"]].round(3).to_string(), flush=True)

# backtest by VIX regime at rebalance date, and by calendar year
reg_rows, yr_rows = [], []
for name in ALL + ["equal_weight"]:
    h = hp[name]
    for g, grp in h.groupby("regime"):
        reg_rows.append({"method": name, "regime": g, "periods": len(grp), "mean_period_return_pct": grp.period_return.mean(),
                         "real_vol_daily_pct": np.sqrt((grp.real_vol ** 2).mean()), "pred_vol_daily_pct": np.sqrt((grp.pred_vol ** 2).mean())})
    s = daily[name]
    for y, grp in s.groupby(s.index.year):
        w_ = (1 + grp / 100).cumprod()
        yr_rows.append({"method": name, "year": y, "return_pct": (w_.iloc[-1] - 1) * 100, "vol_pct": grp.std() * np.sqrt(YEAR),
                        "max_drawdown_pct": (w_ / w_.cummax() - 1).min() * 100})
pd.DataFrame(reg_rows).to_csv(OUTD / "backtest_by_regime.csv", index=False)
pd.DataFrame(yr_rows).to_csv(OUTD / "backtest_by_year.csv", index=False)

# ---- 4. charts
import matplotlib
matplotlib.use("Agg")
def seed_mean(k, fn):
    return pd.concat([fn(daily[f"tf_{k}_s{sd}"]) for sd in SEEDS3], axis=1).mean(axis=1)
wealth_of = lambda s: (1 + s / 100).cumprod()
curves = {m: wealth_of(daily[m]) for m in BASE + ["equal_weight"]}
curves["tf_full"], curves["tf_corr"] = seed_mean("full", wealth_of), seed_mean("corr", wealth_of)
fig, ax = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
for m, c in curves.items():
    ax[0].plot(c.index, c.values, label=m, lw=2 if m == "tf_corr" else 1)
    ax[1].plot(c.index, (c / c.cummax() - 1) * 100, lw=2 if m == "tf_corr" else 1)
ax[0].set_ylabel("Wealth (start = 1)"); ax[0].legend(ncol=3, fontsize=8); ax[1].set_ylabel("Drawdown (%)")
ax[0].set_title("Test period backtest (transformer lines = average of 3 seeds)")
fig.tight_layout(); fig.savefig(OUTD / "chart_wealth_drawdown.png", dpi=130); plt.close(fig)

d_rows = dates[idx_all[rows]]
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(d_rows, real_eq * np.sqrt(YEAR), color="black", lw=1.2, label="realized (next 21 days)")
for m in ("dcc_garch", "ewma", "tf_corr", "tf_full"):
    ax.plot(d_rows, pred_eq[m] * np.sqrt(YEAR), lw=1, label=f"predicted: {m}")
ax.set_ylabel("Equal-weight portfolio vol (% per year)"); ax.legend(fontsize=8); ax.set_title("Predicted vs realized risk")
fig.tight_layout(); fig.savefig(OUTD / "chart_pred_vs_realized.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for m in ("historical", "ewma", "ledoit_wolf", "dcc_garch", "tf_full_s42", "tf_corr_s42"):
    ax[0].plot(dates[reb], np.sort(weights[m], axis=1)[:, -1], lw=1, label=m)
    ax[1].plot(dates[reb], 1 / (weights[m] ** 2).sum(axis=1), lw=1)
ax[0].set_ylabel("Largest single weight"); ax[0].legend(ncol=3, fontsize=8); ax[1].set_ylabel("Effective number of funds")
fig.tight_layout(); fig.savefig(OUTD / "chart_weights.png", dpi=130); plt.close(fig)

piv = sc_vix.pivot(index="scenario", columns="method", values="mean_nll")[SUMM]
ax = piv.plot.bar(figsize=(9, 4), rot=0); ax.set_ylabel("Mean NLL (lower is better)"); ax.set_title("Forecast score by VIX scenario")
plt.tight_layout(); plt.savefig(OUTD / "chart_scenarios.png", dpi=130); plt.close()
print("DONE", flush=True)
