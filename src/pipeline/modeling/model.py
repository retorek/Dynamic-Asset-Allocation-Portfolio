"""Step 10 — the Transformer that turns 63 days of 20 funds into a valid 20 x 20 risk table."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def position_pattern(length: int, width: int) -> torch.Tensor:
    """Fixed sine/cosine pattern that tells the model how many days ago each day was (nothing learned)."""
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


def correlation(profile: torch.Tensor, noise_raw: torch.Tensor) -> torch.Tensor:
    """C from B Bt + diag(noise): a valid correlation table whatever the heads say."""
    noise = F.softplus(noise_raw.squeeze(-1).double())            # (B, N) movement shared with no one, always > 0
    b = profile.double()                                          # (B, N, k) direction profile per fund
    shared = b @ b.transpose(1, 2) + torch.diag_embed(noise)      # (B, N, N)
    d = torch.sqrt(torch.diagonal(shared, dim1=1, dim2=2))        # (B, N)
    return shared / (d.unsqueeze(2) * d.unsqueeze(1))             # unit diagonal


def scale_table(swing: torch.Tensor, corr: torch.Tensor) -> torch.Tensor:
    """Sigma = diag(swing) C diag(swing): symmetric and invertible for positive swings."""
    return swing.unsqueeze(2) * corr * swing.unsqueeze(1)


def build_table(swing_raw: torch.Tensor, profile: torch.Tensor, noise_raw: torch.Tensor) -> torch.Tensor:
    """Risk table straight from the three heads; softplus keeps each fund's swing positive."""
    swing = F.softplus(swing_raw.squeeze(-1).double())            # (B, N) each fund's own swing, always > 0
    return scale_table(swing, correlation(profile, noise_raw))    # (B, N, N) risk table


class RiskTableModel(nn.Module):
    """Time reader (per fund) -> relationship reader (across funds) -> table builder."""

    def __init__(self, n_funds: int, n_features: int, lookback: int, width: int, heads: int,
                 time_layers: int, relation_layers: int, feed_forward: int, profile_size: int, dropout: float, init_swing: float):
        super().__init__()
        # Stage 2, embed
        self.project = nn.Linear(n_features, width)
        self.fund_identity = nn.Embedding(n_funds, width)
        nn.init.normal_(self.fund_identity.weight, std=0.02)
        self.register_buffer("position", position_pattern(lookback, width), persistent=False)
        # Stage 3, time reader
        self.time_reader = encoder(width, heads, time_layers, feed_forward, dropout)
        # Stage 4, relationship reader
        self.relation_reader = encoder(width, heads, relation_layers, feed_forward, dropout)
        # Stage 5, table builder: the three learned heads
        self.swing_head = nn.Linear(width, 1)
        self.direction_head = nn.Linear(width, profile_size)
        self.noise_head = nn.Linear(width, 1)
        nn.init.zeros_(self.swing_head.weight)
        nn.init.constant_(self.swing_head.bias, math.log(math.expm1(init_swing)))   # softplus(bias) = init_swing: start at typical daily volatility (%)

    def read(self, x: torch.Tensor) -> torch.Tensor:
        """Stages 1-4: x (B, N funds, L days, F features) -> one summary per fund (B, N, D)."""
        b, n, length, _ = x.shape                                     # (B, N, L, F): stage 1, the input window

        # Stage 2, embed: F numbers per day become D, then add context
        h = self.project(x)                                           # (B, N, L, D)
        h = h + self.position                                         # fixed: how many days ago each day was
        h = h + self.fund_identity.weight[None, :, None, :]           # learned: which fund the shared reader is reading

        # Stage 3, time reader: the days of one fund look at each other
        h = self.time_reader(h.reshape(b * n, length, -1))            # (B*N, L, D)
        h = h[:, -1].reshape(b, n, -1)                                # keep the latest day: one summary per fund, (B, N, D)

        # Stage 4, relationship reader: the 20 funds look at each other
        return self.relation_reader(h)                                # (B, N, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, N, L, F) -> risk table (B, N, N), float64."""
        h = self.read(x)                                              # (B, N, D): stages 1-4
        # Stage 5, table builder: three heads, then fixed math
        return build_table(self.swing_head(h), self.direction_head(h), self.noise_head(h))   # (B, N, N)


class EwmaCorrected(RiskTableModel):
    """Start from EWMA and learn only corrections, which needs far less data than learning the whole table.

    Sigma = diag(s) [(1 - g) C_ewma + g C_model] diag(s), s = EWMA volatility x exp(swing head), g = sigmoid(gate).
    """

    def __init__(self, *args, gate_init: float):
        super().__init__(*args)
        nn.init.zeros_(self.swing_head.weight)
        nn.init.zeros_(self.swing_head.bias)                          # start exactly at the EWMA volatilities
        self.gate = nn.Parameter(torch.tensor(gate_init))             # sigmoid(gate) = weight on the learned correlation

    def forward(self, x: torch.Tensor, ewma: torch.Tensor) -> torch.Tensor:
        """x (B, N, L, F), ewma (B, N, N) float64 -> risk table (B, N, N), float64."""
        h = self.read(x)                                              # (B, N, D): stages 1-4
        # Stage 5a, split EWMA into volatilities and correlations
        s_e = torch.sqrt(torch.diagonal(ewma, dim1=1, dim2=2))        # (B, N)
        corr_e = ewma / (s_e.unsqueeze(2) * s_e.unsqueeze(1))         # (B, N, N)
        # Stage 5b, the model's corrections
        corr_m = correlation(self.direction_head(h), self.noise_head(h))   # (B, N, N)
        s = s_e * torch.exp(self.swing_head(h).squeeze(-1).double())  # (B, N)
        # Stage 5c, mix the two correlation tables with the gate
        g = torch.sigmoid(self.gate)
        return scale_table(s, (1 - g) * corr_e + g * corr_m)          # (B, N, N)


def build_model(cfg: dict) -> RiskTableModel:
    """Every size comes from config.yaml, so nothing is hard-coded here."""
    m = cfg["model"]
    sizes = (len(cfg["tickers"]), len(cfg["features"]), cfg["lookback"], m["width"], m["heads"],
             m["time_layers"], m["relation_layers"], m["feed_forward"], m["profile_size"], m["dropout"], m["init_swing"])
    if m["kind"] == "full_table":
        return RiskTableModel(*sizes)
    if m["kind"] == "ewma_corrected":
        return EwmaCorrected(*sizes, gate_init=m["gate_init"])
    raise ValueError(f"model.kind must be full_table or ewma_corrected, got {m['kind']!r}")


def count_parameters(model: nn.Module) -> int:
    """Learned numbers, to report the size of the model."""
    return sum(p.numel() for p in model.parameters())
