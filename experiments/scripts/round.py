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

funds = pd.read_parquet(RAW / "funds.parquet").loc[:VAL_END]          # test period sealed here
vix = pd.read_parquet(RAW / "vix.parquet").iloc[:, 0].loc[:VAL_END]
irx = pd.read_parquet(RAW / "irx.parquet").iloc[:, 0].loc[:VAL_END]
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
split = np.where(label_end <= TRAIN_END, "train", np.where(dates[t_idx] > TRAIN_END, "validation", "gap"))
idx_train, idx_val = t_idx[split == "train"], t_idx[split == "validation"]
print({s: int((split == s).sum()) for s in ["train", "validation", "gap"]})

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


idx_all = np.concatenate([idx_train, idx_val])                           # row order of every forecast array below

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
import json
MODEL.update(dropout=0.25, width=32, feed_forward=64)      # combined regularization from the earlier sweep
TRAIN.update(weight_decay=0.1)
import sys
CFG = sys.argv[1]       # one-change variants of the gate-0.5 EWMA-correction model
MODEL.update({"rel2": {"relation_layers": 2}, "prof16": {"profile_size": 16}, "prof4": {"profile_size": 4},
              "wide64": {"width": 64, "feed_forward": 128}}[CFG])


class EwmaCorrected(RiskTableModel):
    """Sigma = diag(s) [(1-g) C_ewma + g C_model] diag(s), s = EWMA volatility * exp(learned correction)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        nn.init.zeros_(self.swing_head.weight)
        nn.init.zeros_(self.swing_head.bias)                # start exactly at the EWMA volatilities
        self.gate = nn.Parameter(torch.tensor(0.0))         # sigmoid(0) = 0.5 weight on the learned correlation at the start (still trainable)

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


def tens(idx, rows):
    x = torch.tensor(np.stack([window(i) for i in idx]), dtype=torch.float32, device=DEVICE)
    y = torch.tensor(np.stack([labels(i) for i in idx]), dtype=torch.float64, device=DEVICE)
    e = torch.tensor(forecasts["ewma"][rows], dtype=torch.float64, device=DEVICE)
    return x, y, e


def torch_nll(sigma, y):
    chol = torch.linalg.cholesky(sigma)
    logdet = 2 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    yt = y.transpose(1, 2)
    quad = (yt * torch.cholesky_solve(yt, chol)).sum(1).mean(1)
    return (0.5 * (logdet + quad + sigma.shape[-1] * math.log(2 * math.pi))).mean()


@torch.no_grad()
def predict(model, x, e):
    model.eval()
    return torch.cat([model(x[s:s + 64], e[s:s + 64]) for s in range(0, len(x), 64)])


def val_nll(model):
    sig = predict(model, x_va, e_va)
    return float(sum(torch_nll(sig[s:s + 64], y_va[s:s + 64]).item() * len(sig[s:s + 64]) for s in range(0, len(sig), 64)) / len(sig))


n_tr = len(idx_train)
x_tr, y_tr, e_tr = tens(idx_train, slice(0, n_tr))
x_va, y_va, e_va = tens(idx_val, slice(n_tr, None))
RUNS = ROOT / "runs"
fc = {}
for seed in (42, 43, 44):
    OUT = RUNS / f"{CFG}_s{seed}"
    if (OUT / "summary.json").exists():
        print("skip", OUT.name); continue
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"seed": seed, "model": MODEL, "train": TRAIN, "note": "gate starts at 0.5, trainable"}, open(OUT / "config.json", "w"), indent=1)
    torch.manual_seed(seed)
    model = EwmaCorrected(len(TICKERS), len(FEATURES), LOOKBACK, **MODEL).to(DEVICE)
    print(f"=== ewmacorr seed {seed}: validation NLL at init {val_nll(model):.3f} (EWMA alone {np.mean([gaussian_nll(forecasts['ewma'][n_tr + k], labels(i)) for k, i in enumerate(idx_val)]):.3f})", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"])
    warm = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: min(1.0, (st + 1) / TRAIN["warmup_steps"]))
    gen = torch.Generator().manual_seed(seed)
    best, log, t0 = {"val": math.inf, "epoch": 0, "state": None}, [], time.time()
    for epoch in range(1, TRAIN["max_epochs"] + 1):
        model.train(); total = 0.0
        order = torch.randperm(len(x_tr), generator=gen).to(DEVICE)
        for s in range(0, len(order), TRAIN["batch_size"]):
            b = order[s:s + TRAIN["batch_size"]]
            loss = torch_nll(model(x_tr[b], e_tr[b]), y_tr[b])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad_clip"])
            opt.step(); warm.step(); total += loss.item() * len(b)
        v = val_nll(model)
        log.append({"epoch": epoch, "train_nll": total / len(x_tr), "val_nll": v, "gate": float(torch.sigmoid(model.gate))})
        print(f"seed {seed} epoch {epoch:3d}  train {total / len(x_tr):8.3f}  validation {v:8.3f}  gate {log[-1]['gate']:.2f}", flush=True)
        if v < best["val"]:
            best = {"val": v, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            torch.save(best["state"], OUT / "best.pt")
        elif epoch - best["epoch"] >= TRAIN["patience"]:
            break
    model.load_state_dict(best["state"])
    pd.DataFrame(log).to_csv(OUT / "train_log.csv", index=False)
    json.dump({"best_val_nll": best["val"], "best_epoch": best["epoch"], "epochs_run": len(log), "seconds": round(time.time() - t0)},
              open(OUT / "summary.json", "w"), indent=1)
    fc[seed] = predict(model, x_va, e_va).cpu().numpy()

# scores and Diebold-Mariano on the validation period
rows_v = np.arange(n_tr, len(idx_all))
base_names = ["ewma", "dcc_garch"]
loss = {(m, k): np.array([fn(forecasts[m][r], labels(idx_all[r])) for r in rows_v]) for m in base_names for k, fn in [("nll", gaussian_nll), ("frobenius", frobenius_gap)]}
for sd, f in fc.items():
    for k, fn in [("nll", gaussian_nll), ("frobenius", frobenius_gap)]:
        loss[(f"{CFG}_s{sd}", k)] = np.array([fn(f[j], labels(idx_val[j])) for j in range(len(idx_val))])
names = base_names + [f"{CFG}_s{sd}" for sd in fc]
print(pd.DataFrame({k: {m: loss[(m, k)].mean() for m in names} for k in ("nll", "frobenius")}).sort_values("nll").round(3))
out = []
for k in ("nll", "frobenius"):
    for sd in fc:
        for ref in base_names:
            d = loss[(f"{CFG}_s{sd}", k)] - loss[(ref, k)]       # negative = ewma-corrected model is better
            fit = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": DM_LAGS})
            out.append({"loss": k, "model": f"{CFG}_s{sd}", "vs": ref, "mean_diff": d.mean(), "t": fit.tvalues[0], "p": fit.pvalues[0]})
dm = pd.DataFrame(out)
print(dm.round(4).to_string(index=False))
dm.to_csv(ROOT / f"dm_{CFG}.csv", index=False)
