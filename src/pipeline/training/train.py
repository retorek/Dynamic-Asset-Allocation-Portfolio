"""Step 11 — train the Transformer on the training examples, stop early on validation loss, save what it produced.

Units everywhere: simple daily returns in %, so risk tables are daily variances in %^2 (same as the baselines).

    python -m pipeline.training.train                                    # train one model per seed
    python -m pipeline.training.train --from-checkpoints experiments/runs/gate50            # score saved weights
    python -m pipeline.training.train --kind full_table --from-checkpoints experiments/runs/combo
"""
import argparse
import copy
import json
import math
import time

import numpy as np
import pandas as pd
import torch

from pipeline.config import checkpoint_dir, clean_dir, forecast_dir, load_config, results_dir
from pipeline.data.examples import get_example
from pipeline.evaluation.metrics import gaussian_nll as numpy_nll
from pipeline.modeling.model import build_model, count_parameters


# ---------- data ----------

def make_tensors(rows: pd.DataFrame, features: np.ndarray, R: np.ndarray, L: int, H: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut every example once: inputs (E, N, L, F) in float32, targets (E, H, N) in float64 for the loss."""
    xs, ys = zip(*(get_example(int(i), features, R, L, H) for i in rows["i"]))
    return torch.tensor(np.stack(xs), dtype=torch.float32), torch.tensor(np.stack(ys), dtype=torch.float64)


def load_data(cfg: dict) -> tuple[tuple, tuple]:
    """Train and validation tensors: (x, y), or (x, ewma, y) when the model corrects EWMA; test is never loaded."""
    L, H = cfg["lookback"], cfg["horizon"]
    features = np.load(clean_dir() / "features_scaled.npy")
    R = np.load(clean_dir() / "returns_pct.npy")
    table = pd.read_csv(clean_dir() / "examples.csv")
    use = table[table["split"].isin(["train", "validation"])].reset_index(drop=True)
    assert (pd.read_csv(forecast_dir() / "index.csv")["i"].to_numpy() == use["i"].to_numpy()).all(), "order differs from the baselines"
    ewma = torch.tensor(np.load(forecast_dir() / "ewma.npy"), dtype=torch.float64) if cfg["model"]["kind"] == "ewma_corrected" else None
    parts = []
    for split in ("train", "validation"):
        rows = (use["split"] == split).to_numpy()
        x, y = make_tensors(use[rows], features, R, L, H)
        parts.append((x, y) if ewma is None else (x, ewma[torch.from_numpy(rows)], y))
    return parts[0], parts[1]


# ---------- loss ----------

def gaussian_nll(sigma: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Same score as metrics.gaussian_nll, batched, so training numbers compare directly with the baselines."""
    n = sigma.shape[-1]
    chol = torch.linalg.cholesky(sigma)                                        # (B, N, N)
    logdet = 2 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)     # (B,)
    yt = y.transpose(1, 2)                                                     # (B, N, H)
    quad = (yt * torch.cholesky_solve(yt, chol)).sum(1).mean(1)                # (B,) y' Sigma^-1 y, averaged over the H days
    return (0.5 * (logdet + quad + n * math.log(2 * math.pi))).mean()


# ---------- training loop ----------

def make_optimizer(model: torch.nn.Module, tcfg: dict):
    """AdamW, with a learning rate that warms up from small so the first steps do not blow up the attention."""
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    warmup = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / tcfg["warmup_steps"]))
    return opt, warmup


def train_epoch(model, opt, warmup, data: tuple, tcfg: dict, gen: torch.Generator) -> float:
    """One pass over the training examples in random order; returns the mean training loss."""
    model.train()
    *inputs, y = data
    order = torch.randperm(len(y), generator=gen)
    total = 0.0
    for start in range(0, len(y), tcfg["batch_size"]):
        batch = order[start: start + tcfg["batch_size"]]
        loss = gaussian_nll(model(*(t[batch] for t in inputs)), y[batch])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        opt.step()
        warmup.step()
        total += loss.item() * len(batch)
    return total / len(y)


@torch.no_grad()
def evaluate(model, data: tuple, batch_size: int) -> float:
    """Mean loss on examples the model does not train on (dropout off)."""
    model.eval()
    *inputs, y = data
    total = 0.0
    for start in range(0, len(y), batch_size):
        sigma = model(*(t[start: start + batch_size] for t in inputs))
        total += gaussian_nll(sigma, y[start: start + batch_size]).item() * len(sigma)
    return total / len(y)


def fit(model, train, val, tcfg: dict, seed: int, ckpt_path) -> tuple[dict, pd.DataFrame]:
    """Train until validation loss has not improved for `patience` epochs, then restore the best weights; the best are on disk after every improvement."""
    opt, warmup = make_optimizer(model, tcfg)
    gen = torch.Generator().manual_seed(seed)
    best = {"val_nll": math.inf, "epoch": 0, "state": copy.deepcopy(model.state_dict())}  # start state, so a NaN loss cannot leave None
    log = []
    for epoch in range(1, tcfg["max_epochs"] + 1):
        start = time.time()
        train_nll = train_epoch(model, opt, warmup, train, tcfg, gen)
        val_nll = evaluate(model, val, tcfg["batch_size"])
        gate = {"gate": float(torch.sigmoid(model.gate))} if hasattr(model, "gate") else {}
        log.append({"epoch": epoch, "train_nll": train_nll, "val_nll": val_nll, **gate, "seconds": round(time.time() - start, 1)})
        print(f"epoch {epoch:3d}  train {train_nll:8.3f}  validation {val_nll:8.3f}  ({log[-1]['seconds']} s)")
        if val_nll < best["val_nll"]:
            best = {"val_nll": val_nll, "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            torch.save(best["state"], ckpt_path)
        elif epoch - best["epoch"] >= tcfg["patience"]:
            break
    model.load_state_dict(best["state"])
    return best, pd.DataFrame(log)


# ---------- what the model produced ----------

@torch.no_grad()
def predict(model, inputs: tuple, batch_size: int) -> np.ndarray:
    """Risk tables (E, N, N), float64, in the order of the examples."""
    model.eval()
    return torch.cat([model(*(t[s: s + batch_size] for t in inputs)) for s in range(0, len(inputs[0]), batch_size)]).numpy()


def mean_nll(tables: np.ndarray, y: torch.Tensor) -> float:
    """Same score as the baselines, on a set of saved tables."""
    return float(np.mean([numpy_nll(sigma, days) for sigma, days in zip(tables, y.numpy())]))


def one_seed(cfg: dict, train: tuple, val: tuple, seed: int, checkpoints: str | None) -> tuple[torch.nn.Module, pd.DataFrame]:
    """A model for one seed: trained from scratch, or loaded from <checkpoints>_s<seed>/best.pt."""
    torch.manual_seed(seed)
    model = build_model(cfg)
    if checkpoints:
        model.load_state_dict(torch.load(f"{checkpoints}_s{seed}/best.pt", map_location="cpu"), strict=True)
        return model, pd.DataFrame()
    path = checkpoint_dir() / f"{cfg['model']['kind']}_seed{seed}.pt"
    best, log = fit(model, train, val, cfg["train"], seed, path)
    print(f"seed {seed}: best validation {best['val_nll']:.3f} at epoch {best['epoch']}, saved to {path}")
    return model, log.assign(seed=seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the model, or score saved weights without training.")
    parser.add_argument("--from-checkpoints", help="run prefix, e.g. experiments/runs/gate50")
    parser.add_argument("--kind", choices=["ewma_corrected", "full_table"], help="override model.kind from config.yaml")
    args = parser.parse_args()
    cfg = load_config()
    cfg["model"]["kind"] = args.kind or cfg["model"]["kind"]
    kind, tcfg = cfg["model"]["kind"], cfg["train"]
    train, val = load_data(cfg)

    tables, logs, scores = [], [], {}
    for seed in tcfg["seeds"]:
        model, log = one_seed(cfg, train, val, seed, args.from_checkpoints)
        tables.append(predict(model, (*(torch.cat([a, b]) for a, b in zip(train[:-1], val[:-1])),), tcfg["batch_size"]))
        scores[str(seed)] = mean_nll(tables[-1][len(train[-1]):], val[-1])
        logs.append(log)
    ensemble = np.mean(tables, axis=0)
    np.save(forecast_dir() / f"transformer_{kind}.npy", ensemble)          # train then validation, in index.csv order
    summary = {"kind": kind, "n_parameters": count_parameters(model), "source": args.from_checkpoints or "trained",
               "val_nll_per_seed": scores, "val_nll_seed_mean": float(np.mean(list(scores.values()))),
               "val_nll_of_average_table": mean_nll(ensemble[len(train[-1]):], val[-1])}
    print(json.dumps(summary, indent=2))
    # git-ignored folder on purpose: the committed results/ files are the record of round 1 and stay unchanged
    (forecast_dir() / f"scores_{kind}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not args.from_checkpoints:
        pd.concat(logs).to_csv(forecast_dir() / f"train_log_{kind}.csv", index=False)


if __name__ == "__main__":
    main()
