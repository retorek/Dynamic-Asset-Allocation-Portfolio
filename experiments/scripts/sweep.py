import torch
forecasts = {}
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
SEEDS = [SEED]                      # one model per seed; the first one is "the" Transformer below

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

def make_tensors(idx: np.ndarray):
    x = torch.tensor(np.stack([window(i) for i in idx]), dtype=torch.float32, device=DEVICE)
    y = torch.tensor(np.stack([labels(i) for i in idx]), dtype=torch.float64, device=DEVICE)
    return x, y


def torch_nll(sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Same score as gaussian_nll above, batched."""
    chol = torch.linalg.cholesky(sigma)
    logdet = 2 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    yt = y.transpose(1, 2)
    quad = (yt * torch.cholesky_solve(yt, chol)).sum(1).mean(1)
    return (0.5 * (logdet + quad + sigma.shape[-1] * math.log(2 * math.pi))).mean()


@torch.no_grad()
def evaluate(model, x, y) -> float:
    model.eval()
    bs = TRAIN["batch_size"]
    return sum(torch_nll(model(x[s:s + bs]), y[s:s + bs]).item() * len(x[s:s + bs]) for s in range(0, len(x), bs)) / len(x)


@torch.no_grad()
def predict(model, x) -> np.ndarray:
    model.eval()
    bs = TRAIN["batch_size"]
    return torch.cat([model(x[s:s + bs]) for s in range(0, len(x), bs)]).cpu().numpy()


def train_one(seed: int):
    """Train one model until validation loss has not improved for `patience` epochs; returns best info and its forecasts."""
    model = new_model(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"])
    warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / TRAIN["warmup_steps"]))
    gen = torch.Generator().manual_seed(seed)
    best = {"val_nll": math.inf, "epoch": 0, "state": copy.deepcopy(model.state_dict())}
    log = []
    for epoch in range(1, TRAIN["max_epochs"] + 1):
        start, total = time.time(), 0.0
        model.train()
        order = torch.randperm(len(x_train), generator=gen).to(DEVICE)
        for s in range(0, len(order), TRAIN["batch_size"]):
            b = order[s:s + TRAIN["batch_size"]]
            loss = torch_nll(model(x_train[b]), y_train[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad_clip"])
            opt.step()
            warmup.step()
            total += loss.item() * len(b)
        train_loss, val_loss = total / len(x_train), evaluate(model, x_val, y_val)
        log.append({"epoch": epoch, "train_nll": train_loss, "val_nll": val_loss})
        print(f"seed {seed} epoch {epoch:3d}  train {train_loss:8.3f}  validation {val_loss:8.3f}  ({time.time() - start:.1f} s)")
        if val_loss < best["val_nll"]:
            best = {"val_nll": val_loss, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            torch.save(best["state"], OUT / "best.pt")
        elif epoch - best["epoch"] >= TRAIN["patience"]:
            break
    model.load_state_dict(best["state"])
    pd.DataFrame(log).to_csv(OUT / "train_log.csv", index=False)
    return best, predict(model, torch.cat([x_train, x_val]))        # forecast rows follow idx_all


x_train, y_train = make_tensors(idx_train)
x_val, y_val = make_tensors(idx_val)
import json, shutil
BASE_MODEL, BASE_TRAIN = dict(MODEL), dict(TRAIN)
S1 = ({"dropout": 0.4, "width": 32, "feed_forward": 64}, {"weight_decay": 0.1})    # combo with more dropout
S2 = ({"dropout": 0.4, "width": 24, "feed_forward": 48}, {"weight_decay": 0.3})    # smaller and heavier decay too
CONFIGS = {f"{n}_s{sd}": (*cfg, sd) for n, cfg in [("strong1", S1), ("strong2", S2)] for sd in (42, 43, 44)}
RUNS = ROOT / "runs"
for name, (m_over, t_over, run_seed) in CONFIGS.items():
    OUT = RUNS / name
    if (OUT / "summary.json").exists():
        print("skip (already done):", name)
        continue
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL, TRAIN = {**BASE_MODEL, **m_over}, {**BASE_TRAIN, **t_over}
    json.dump({"seed": run_seed, "model": MODEL, "train": TRAIN}, open(OUT / "config.json", "w"), indent=1)
    print(f"=== {name}: model {m_over} train {t_over}", flush=True)
    t0 = time.time()
    best, _ = train_one(run_seed)
    n_epochs = len(pd.read_csv(OUT / "train_log.csv"))
    json.dump({"best_val_nll": best["val_nll"], "best_epoch": best["epoch"], "epochs_run": n_epochs,
               "seconds": round(time.time() - t0)}, open(OUT / "summary.json", "w"), indent=1)

rows = []
for p in sorted(RUNS.glob("*/summary.json")):
    rows.append({"run": p.parent.name, "seed": json.load(open(p.parent / "config.json")).get("seed"), **json.load(open(p)), **json.load(open(p.parent / "config.json"))["train"],
                 **{k: v for k, v in json.load(open(p.parent / "config.json"))["model"].items() if k in ("width", "dropout")}})
table = pd.DataFrame(rows).sort_values("best_val_nll")
table.to_csv(RUNS / "summary.csv", index=False)
print(table[["run", "seed", "best_val_nll", "best_epoch", "epochs_run", "seconds", "width", "dropout", "lr", "weight_decay"]].round(3).to_string(index=False))
