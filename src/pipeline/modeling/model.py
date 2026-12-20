"""Step 6 (v2) — the Transformer that turns 63 days of 20 funds plus EWMA hints into a valid 20 x 20 risk table."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from pipeline.config import used_features

# The inference fast path returns NaN on CUDA once the attention bias is non-zero; the normal path is exact.
if hasattr(torch.backends, "mha"):   # older torch (the CPU test environment) has no switch
    torch.backends.mha.set_fastpath_enabled(False)


def position_pattern(length: int, width: int) -> torch.Tensor:
    """Fixed sine/cosine pattern that tells the model how long ago each position was (nothing learned)."""
    days_ago = torch.arange(length - 1, -1, -1, dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, width, 2, dtype=torch.float32) * (-math.log(10000.0) / width))
    pattern = torch.zeros(length, width)
    pattern[:, 0::2] = torch.sin(days_ago * freq)
    pattern[:, 1::2] = torch.cos(days_ago * freq)
    return pattern


def encoder(width: int, heads: int, layers: int, feed_forward: int, dropout: float) -> nn.TransformerEncoder:
    """Pre-norm encoder with GELU feed-forward, as in the design; no mask, since a window holds only past days."""
    layer = nn.TransformerEncoderLayer(width, heads, feed_forward, dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


def build_table(swing_raw: torch.Tensor, profile: torch.Tensor, noise_raw: torch.Tensor) -> torch.Tensor:
    """Sigma = diag(swing) C diag(swing), with C from B Bt + diag(noise): symmetric and invertible whatever the heads say."""
    swing = F.softplus(swing_raw.squeeze(-1).double())            # (B, N) each fund's own swing, always > 0
    noise = F.softplus(noise_raw.squeeze(-1).double())            # (B, N) movement shared with no one, always > 0
    b = profile.double()                                          # (B, N, k) direction profile per fund
    shared = b @ b.transpose(1, 2) + torch.diag_embed(noise)      # (B, N, N)
    d = torch.sqrt(torch.diagonal(shared, dim1=1, dim2=2))        # (B, N)
    corr = shared / (d.unsqueeze(2) * d.unsqueeze(1))             # unit diagonal: a correlation table
    return swing.unsqueeze(2) * corr * swing.unsqueeze(1)         # (B, N, N) risk table


class RiskTableModel(nn.Module):
    """Patch time reader (per fund) -> hint -> relationship reader (across funds, EWMA correlations as attention bias) -> table."""

    def __init__(self, n_funds: int, n_features: int, lookback: int, n_speeds: int, width: int, heads: int,
                 time_layers: int, relation_layers: int, feed_forward: int, profile_size: int, dropout: float,
                 init_swing: float, patch_len: int, time_reader: str, fund_identity: bool):
        super().__init__()
        if lookback % patch_len:
            raise ValueError(f"look-back {lookback} must be a multiple of patch_len {patch_len}")
        self.heads, self.patch_len, self.gru = heads, patch_len, time_reader == "gru"
        # Stages 1-2, time reader
        if self.gru:
            self.time_reader = nn.GRU(n_features, width, batch_first=True)
        else:
            self.project = nn.Linear(patch_len * n_features, width)
            self.register_buffer("position", position_pattern(lookback // patch_len, width), persistent=False)
            self.time_reader = encoder(width, heads, time_layers, feed_forward, dropout)
        self.fund_identity = None
        if fund_identity:
            self.fund_identity = nn.Embedding(n_funds, width)
            nn.init.normal_(self.fund_identity.weight, std=0.02)
        # Stage 3, per-fund hint: the EWMA volatilities
        self.vol_hint = nn.Linear(n_speeds, width)
        # Stage 4, relationship reader; the learned (heads x speeds) weights start at 0 = ignore the correlation hint
        self.relation_reader = encoder(width, heads, relation_layers, feed_forward, dropout)
        self.hint_weights = nn.Parameter(torch.zeros(heads, n_speeds))
        # Stage 5, table builder: the three learned heads
        self.swing_head = nn.Linear(width, 1)
        self.direction_head = nn.Linear(width, profile_size)
        self.noise_head = nn.Linear(width, 1)
        nn.init.zeros_(self.swing_head.weight)
        nn.init.constant_(self.swing_head.bias, math.log(math.expm1(init_swing)))   # softplus(bias) = init_swing: start at typical daily volatility (%)

    def forward(self, x: torch.Tensor, hints: torch.Tensor) -> torch.Tensor:
        """x (B, N funds, L days, F features), hints (B, S speeds, N, N) -> risk table (B, N, N), float64."""
        b, n, length, f = x.shape                                     # stage 1: the input window

        # Stages 1-2, time reader: the days of one fund look at each other, one summary per fund
        if self.gru:
            h = self.time_reader(x.reshape(b * n, length, f))[1][-1]  # (B*N, D) last hidden state
        else:
            h = self.project(x.reshape(b * n, length // self.patch_len, self.patch_len * f))   # (B*N, P, D) 9 patches of 7 days
            h = self.time_reader(h + self.position)                   # (B*N, P, D) fixed: how many patches ago
            h = h[:, -1]                                              # latest patch, (B*N, D)
        h = h.reshape(b, n, -1)                                       # (B, N, D)
        if self.fund_identity is not None:
            h = h + self.fund_identity.weight[None]                   # learned: which fund (comparison option)

        # Stage 3, per-fund hint: log EWMA volatilities at each speed
        vols = torch.log(torch.diagonal(hints, dim1=2, dim2=3)).mul(0.5).transpose(1, 2)   # (B, N, S)
        h = h + self.vol_hint(vols.to(h.dtype))                           # (B, N, D)

        # Stage 4, relationship reader: attention between funds, biased by the EWMA correlations
        d = torch.sqrt(torch.diagonal(hints, dim1=2, dim2=3))         # (B, S, N)
        corr = (hints / (d.unsqueeze(3) * d.unsqueeze(2))).to(h.dtype)    # (B, S, N, N)
        bias = torch.einsum("hs,bsij->bhij", self.hint_weights, corr)  # (B, heads, N, N)
        h = self.relation_reader(h, mask=bias.reshape(b * self.heads, n, n))   # (B, N, D)

        # Stage 5, table builder: three heads, then fixed math
        return build_table(self.swing_head(h), self.direction_head(h), self.noise_head(h))   # (B, N, N)


def build_model(cfg: dict) -> RiskTableModel:
    """Every size comes from config.yaml, so nothing is hard-coded here."""
    m = cfg["model"]
    return RiskTableModel(len(cfg["tickers"]), len(used_features(cfg)), cfg["lookback"], len(cfg["hint_lambdas"]),
                          m["width"], m["heads"], m["time_layers"], m["relation_layers"], m["feed_forward"],
                          m["profile_size"], m["dropout"], m["init_swing"], m["patch_len"], m["time_reader"],
                          m["fund_identity"])


def count_parameters(model: nn.Module) -> int:
    """Learned numbers, to compare model sizes (version 1 had 103,114)."""
    return sum(p.numel() for p in model.parameters())
