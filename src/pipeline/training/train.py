"""Step 7 (v2) — train the Transformer on the training examples, stop early on validation loss, save what it produced.

Units everywhere: simple daily returns in %, so risk tables are daily variances in %^2 (same as the baselines).
"""
import copy
import json
import math
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from pipeline.config import checkpoint_dir, clean_dir, forecast_dir, load_config, results_dir, used_features
from pipeline.data.examples import get_example, load_feature_dates
from pipeline.evaluation.backtest import validation_portfolio_vols
from pipeline.evaluation.metrics import gaussian_nll as numpy_nll
from pipeline.modeling.model import build_model, count_parameters

RETURN_LIKE = ["log_ret", "ret_21"]                            # scale with the returns
LOG_VOL_LIKE = ["swing_5", "hl_range", "down_vol_21", "log_vix"]  # logged volatility levels: shift by log k


# ---------- data ----------

def make_tensors(rows: pd.DataFrame, features: np.ndarray, hints: np.ndarray, R: np.ndarray, L: int, H: int, device: str):
    """Cut every example once: inputs (E, N, L, F) float32, hints (E, S, N, N) and targets (E, H, N) float64."""
    xs, ys = zip(*(get_example(int(i), features, R, L, H) for i in rows["i"]))
    return (torch.tensor(np.stack(xs), dtype=torch.float32, device=device),
            torch.tensor(hints[rows["i"].to_numpy()], dtype=torch.float64, device=device),
            torch.tensor(np.stack(ys), dtype=torch.float64, device=device))


def load_data(cfg: dict) -> dict:
    """Train and validation tensors on the device; test examples are never loaded."""
    names = json.loads((clean_dir() / "feature_names.json").read_text(encoding="utf-8"))
    used = used_features(cfg)
    features = np.load(clean_dir() / "features_scaled.npy")[..., [names.index(n) for n in used]]
    hints, R = np.load(clean_dir() / "hints.npy"), np.load(clean_dir() / "returns_pct.npy")
    table = pd.read_csv(clean_dir() / "examples.csv")
    use = table[table["split"].isin(["train", "validation"])].reset_index(drop=True)
    assert not (use["split"] == "test").any() and (pd.read_csv(forecast_dir() / "index.csv")["i"].to_numpy() == use["i"].to_numpy()).all()
    L, H, dev = cfg["lookback"], cfg["horizon"], cfg["train"]["device"]
    scaler = json.loads((results_dir() / "scaler.json").read_text(encoding="utf-8"))
    pick = [scaler["names"].index(n) for n in used]
    return {"train": make_tensors(use[use["split"] == "train"], features, hints, R, L, H, dev),
            "val": make_tensors(use[use["split"] == "validation"], features, hints, R, L, H, dev),
            "val_i": use.loc[use["split"] == "validation", "i"].to_numpy(), "R": R, "dates": load_feature_dates(),
            "n_train": int((use["split"] == "train").sum()), "used": used,
            "scale": (torch.tensor(np.array(scaler["mean"])[pick], dtype=torch.float32, device=dev),
                      torch.tensor(np.array(scaler["std"])[pick], dtype=torch.float32, device=dev))}


# ---------- loss ----------

def gaussian_nll(sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Same score as metrics.gaussian_nll, batched, so training numbers compare directly with the baselines."""
    n = sigma.shape[-1]
    chol = torch.linalg.cholesky(sigma)                                        # (B, N, N)
    logdet = 2 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)     # (B,)
    yt = y.transpose(1, 2)                                                     # (B, N, H)
    quad = (yt * torch.cholesky_solve(yt, chol)).sum(1).mean(1)                # (B,) y' Sigma^-1 y, averaged over the H days
    return (0.5 * (logdet + quad + n * math.log(2 * math.pi))).mean()


def portfolio_term(sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Squared return of the table's own min-variance portfolio (shorts allowed): a good table makes it small."""
    ones = torch.ones(*sigma.shape[:2], 1, dtype=sigma.dtype, device=sigma.device)
    z = torch.cholesky_solve(ones, torch.linalg.cholesky(sigma))               # Sigma^-1 1
    w = z / z.sum(1, keepdim=True)                                             # (B, N, 1)
    return ((y @ w) ** 2).mean()                                               # mean over examples and the H days


def training_loss(sigma: torch.Tensor, y: torch.Tensor, weight: float) -> torch.Tensor:
    """NLL plus weight x portfolio term; the term is skipped when its weight is 0."""
    loss = gaussian_nll(sigma, y)
    return loss + weight * portfolio_term(sigma, y) if weight else loss


# ---------- augmentation ----------

def rescale_volatility(x, hints, y, k: torch.Tensor, scale: tuple, used: list[str]):
    """Pretend the market was k times as volatile (k per example), working directly on the scaled features.

    Assumptions: returns, unscaled log_ret and ret_21, and targets scale by k; hint tables by k^2; logged volatility
    features (swing_5, hl_range, down_vol_21) and log_vix rise by log k (VIX is assumed to scale with market
    volatility). Correlations, vix_change_21, vix_slope, credit_21 and rel_volume are unchanged. In scaled units
    z = (v - mean) / std, so v * k becomes k z + (k - 1) mean / std and log v + log k becomes z + log k / std.
    """
    mean, std = scale
    ret = torch.tensor([n in RETURN_LIKE for n in used], device=x.device)
    log_vol = torch.tensor([n in LOG_VOL_LIKE for n in used], device=x.device)
    kk = k.view(-1, 1, 1, 1).float()
    x = x + ret * (kk - 1) * (x + mean / std) + log_vol * torch.log(kk) / std
    return x, hints * (k.view(-1, 1, 1, 1) ** 2), y * k.view(-1, 1, 1)


def make_augment(vcfg: dict, scale: tuple, used: list[str]):
    """None when volatility rescaling is off; otherwise a function applied to each training batch."""
    if not vcfg["enabled"]:
        return None

    def augment(x, hints, y, gen):
        u = torch.rand(len(x), generator=gen).to(x.device)
        log_k = math.log(vcfg["k_min"]) + torch.rand(len(x), generator=gen).to(x.device) * (math.log(vcfg["k_max"]) - math.log(vcfg["k_min"]))
        k = torch.where(u < vcfg["prob"], torch.exp(log_k), torch.ones_like(u)).double()
        return rescale_volatility(x, hints, y, k, scale, used)
    return augment


def shuffle_funds(x, hints, y, gen):
    """One random fund order per batch, applied to inputs, hints and targets together."""
    p = torch.randperm(x.shape[1], generator=gen).to(x.device)
    return x[:, p], hints[:, :, p][:, :, :, p], y[:, :, p]


# ---------- training loop ----------

def make_optimizer(model: torch.nn.Module, tcfg: dict):
    """AdamW, with a learning rate that warms up from small so the first steps do not blow up the attention."""
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / tcfg["warmup_steps"]))
    return opt, warmup


def train_epoch(model, ema, opt, warmup, train, tcfg: dict, gen: torch.Generator, augment=None) -> float:
    """One pass over the training examples in random order; returns the mean training loss."""
    model.train()
    x, hints, y = train
    order = torch.randperm(len(x), generator=gen).to(x.device)
    total = 0.0
    for start in range(0, len(x), tcfg["batch_size"]):
        b = order[start: start + tcfg["batch_size"]]
        xb, hb, yb = x[b], hints[b], y[b]
        if augment:
            xb, hb, yb = augment(xb, hb, yb, gen)
        if tcfg["shuffle_funds"]:
            xb, hb, yb = shuffle_funds(xb, hb, yb, gen)
        loss = training_loss(model(xb, hb), yb, tcfg["portfolio_weight"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        opt.step()
        warmup.step()
        ema.update_parameters(model)
        total += loss.item() * len(b)
    return total / len(x)


@torch.no_grad()
def predict(model, x: torch.Tensor, hints: torch.Tensor, batch_size: int) -> np.ndarray:
    """Risk tables (E, N, N), float64, in the order of the examples."""
    model.eval()
    return torch.cat([model(x[s: s + batch_size], hints[s: s + batch_size]) for s in range(0, len(x), batch_size)]).cpu().numpy()


@torch.no_grad()
def evaluate(model, x, hints, y, batch_size: int) -> float:
    """Mean NLL on examples the model does not train on (dropout off)."""
    model.eval()
    total = sum(gaussian_nll(model(x[s: s + batch_size], hints[s: s + batch_size]), y[s: s + batch_size]).item() * len(x[s: s + batch_size])
                for s in range(0, len(x), batch_size))
    return total / len(x)


def fit(model, train, val, tcfg: dict, seed: int, ckpt_path, augment=None, should_stop=None) -> tuple[dict, pd.DataFrame]:
    """Train until validation NLL has not improved for `patience` epochs; the EMA weights are evaluated, kept and saved."""
    opt, warmup = make_optimizer(model, tcfg)
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(tcfg["ema_decay"]))
    gen = torch.Generator().manual_seed(seed)
    best = {"val_nll": math.inf, "epoch": 0, "state": copy.deepcopy(ema.module.state_dict())}  # start state, so a NaN loss cannot leave None
    log = []
    for epoch in range(1, tcfg["max_epochs"] + 1):
        start = time.time()
        train_nll = train_epoch(model, ema, opt, warmup, train, tcfg, gen, augment)
        val_nll = evaluate(ema.module, *val, tcfg["batch_size"])
        log.append({"epoch": epoch, "train_loss": train_nll, "val_nll": val_nll, "seconds": round(time.time() - start, 1)})
        print(f"epoch {epoch:3d}  train {train_nll:8.3f}  validation {val_nll:8.3f}  ({log[-1]['seconds']} s)")
        if val_nll < best["val_nll"]:
            best = {"val_nll": val_nll, "epoch": epoch, "state": copy.deepcopy(ema.module.state_dict())}
            torch.save(best["state"], ckpt_path)
        elif epoch - best["epoch"] >= tcfg["patience"]:
            break
        if should_stop and should_stop(epoch, best["val_nll"]):
            break
    model.load_state_dict(best["state"])
    return best, pd.DataFrame(log)


def train_one(cfg: dict, data: dict, seed: int, ckpt_path, should_stop=None) -> dict:
    """One seeded model from scratch: fit, then its tables for train + validation examples and its validation scores."""
    tcfg = cfg["train"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = build_model(cfg).to(tcfg["device"])
    start = time.time()
    augment = make_augment(tcfg["vol_rescale"], data["scale"], data["used"])
    best, log = fit(model, data["train"], data["val"], tcfg, seed, ckpt_path, augment, should_stop)
    tables = {k: predict(model, data[k][0], data[k][1], tcfg["batch_size"]) for k in ("train", "val")}
    return {"seed": seed, "best": best, "log": log, "tables": tables, "n_parameters": count_parameters(model),
            "seconds": round(time.time() - start, 1), "model": model}


def val_scores(cfg: dict, data: dict, val_tables: np.ndarray) -> dict:
    """Validation NLL and realized min-variance portfolio volatility (both rules) of a set of tables."""
    nll = float(np.mean([numpy_nll(s, y) for s, y in zip(val_tables, data["val"][2].cpu().numpy())]))
    vols = validation_portfolio_vols(dict(zip(data["val_i"], val_tables)), data["R"], data["dates"], cfg)
    return {"val_nll": nll, "val_vol_uncapped": vols["uncapped"], "val_vol_capped": vols["capped"]}


@torch.no_grad()
def initial_loss_terms(cfg: dict, data: dict, seed: int) -> dict:
    """Typical size of each loss term on training data at initialisation, to choose the portfolio weight."""
    torch.manual_seed(seed)
    model = build_model(cfg).to(cfg["train"]["device"]).eval()
    x, hints, y = data["train"]
    sigma = torch.cat([model(x[s: s + 64], hints[s: s + 64]) for s in range(0, len(x), 64)])
    nll, term = gaussian_nll(sigma, y).item(), portfolio_term(sigma, y).item()
    return {"nll": nll, "portfolio_term": term, "ratio_nll_over_term": nll / term}


def main(tag: str = "v2") -> None:
    """tag v2 = the configured model; tag gru = the same settings with the GRU time reader (comparison)."""
    cfg = load_config()
    if tag == "gru":
        cfg["model"]["time_reader"] = "gru"
    tcfg = cfg["train"]
    if tcfg["device"] == "cuda" and not torch.cuda.is_available():
        raise SystemExit("train.device is cuda but CUDA is not available (run from WSL, see the task file Step 0)")
    data = load_data(cfg)
    init = initial_loss_terms(cfg, data, cfg["seed"])
    print("loss terms at initialisation:", init)
    runs = []
    for k in range(tcfg["n_seeds"]):
        seed = cfg["seed"] + k
        run = train_one(cfg, data, seed, checkpoint_dir() / f"transformer_{tag}_seed{seed}.pt")
        run["scores"] = val_scores(cfg, data, run["tables"]["val"])
        runs.append(run)
        print(f"seed {seed}: {run['scores']}  best epoch {run['best']['epoch']}  {run['seconds']} s")
    ensemble = {k: np.mean([r["tables"][k] for r in runs], axis=0) for k in ("train", "val")}
    np.save(forecast_dir() / f"transformer_{tag}.npy", np.concatenate([ensemble["train"], ensemble["val"]]))
    pd.concat([r["log"].assign(seed=r["seed"]) for r in runs]).to_csv(results_dir() / f"train_log_{tag}.csv", index=False)
    nlls = [r["scores"]["val_nll"] for r in runs]
    summary = {"initial_loss_terms": init, "n_parameters": runs[0]["n_parameters"],
               "seeds": {r["seed"]: {**r["scores"], "best_epoch": r["best"]["epoch"],
                                     "stopped_epoch": int(r["log"]["epoch"].iloc[-1]), "seconds": r["seconds"],
                                     "seconds_per_epoch": round(r["seconds"] / len(r["log"]), 2)} for r in runs},
               "val_nll_mean": float(np.mean(nlls)), "val_nll_std_across_seeds": float(np.std(nlls)),
               "ensemble": val_scores(cfg, data, ensemble["val"])}
    (results_dir() / f"train_checks_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
