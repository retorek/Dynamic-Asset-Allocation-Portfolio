"""Step 11 — train the Transformer on the training examples, stop early on validation loss, save what it produced.

Units everywhere: simple daily returns in %, so risk tables are daily variances in %^2 (same as the baselines).
"""
import copy
import json
import math
import time

import numpy as np
import pandas as pd
import torch

from pipeline.config import checkpoint_dir, clean_dir, forecast_dir, load_config, results_dir
from pipeline.data.examples import get_example
from pipeline.modeling.model import build_model, count_parameters


# ---------- data ----------

def make_tensors(rows: pd.DataFrame, features: np.ndarray, R: np.ndarray, L: int, H: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Cut every example once: inputs (E, N, L, F) in float32, targets (E, H, N) in float64 for the loss."""
    xs, ys = zip(*(get_example(int(i), features, R, L, H) for i in rows["i"]))
    return torch.tensor(np.stack(xs), dtype=torch.float32), torch.tensor(np.stack(ys), dtype=torch.float64)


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


def train_epoch(model, opt, warmup, x, y, tcfg: dict, gen: torch.Generator) -> float:
    """One pass over the training examples in random order; returns the mean training loss."""
    model.train()
    order = torch.randperm(len(x), generator=gen)
    total = 0.0
    for start in range(0, len(x), tcfg["batch_size"]):
        batch = order[start: start + tcfg["batch_size"]]
        loss = gaussian_nll(model(x[batch]), y[batch])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
        opt.step()
        warmup.step()
        total += loss.item() * len(batch)
    return total / len(x)


@torch.no_grad()
def evaluate(model, x, y, batch_size: int) -> float:
    """Mean loss on examples the model does not train on (dropout off)."""
    model.eval()
    total = 0.0
    for start in range(0, len(x), batch_size):
        total += gaussian_nll(model(x[start: start + batch_size]), y[start: start + batch_size]).item() * len(x[start: start + batch_size])
    return total / len(x)


def fit(model, train_xy, val_xy, tcfg: dict, seed: int, ckpt_path) -> tuple[dict, pd.DataFrame]:
    """Train until validation loss has not improved for `patience` epochs, then restore the best weights; the best are on disk after every improvement."""
    opt, warmup = make_optimizer(model, tcfg)
    gen = torch.Generator().manual_seed(seed)
    best = {"val_nll": math.inf, "epoch": 0, "state": copy.deepcopy(model.state_dict())}  # start state, so a NaN loss cannot leave None
    log = []
    for epoch in range(1, tcfg["max_epochs"] + 1):
        start = time.time()
        train_nll = train_epoch(model, opt, warmup, *train_xy, tcfg, gen)
        val_nll = evaluate(model, *val_xy, tcfg["batch_size"])
        log.append({"epoch": epoch, "train_nll": train_nll, "val_nll": val_nll, "seconds": round(time.time() - start, 1)})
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
def predict(model, x: torch.Tensor, batch_size: int) -> np.ndarray:
    """Risk tables (E, N, N), float64, in the order of the examples."""
    model.eval()
    return torch.cat([model(x[start: start + batch_size]) for start in range(0, len(x), batch_size)]).numpy()


def main() -> None:
    cfg = load_config()
    L, H, tcfg, seed = cfg["lookback"], cfg["horizon"], cfg["train"], cfg["seed"]
    torch.manual_seed(seed)

    features = np.load(clean_dir() / "features_scaled.npy")
    R = np.load(clean_dir() / "returns_pct.npy")
    table = pd.read_csv(clean_dir() / "examples.csv")
    use = table[table["split"].isin(["train", "validation"])].reset_index(drop=True)   # test examples are never loaded
    assert (pd.read_csv(forecast_dir() / "index.csv")["i"].to_numpy() == use["i"].to_numpy()).all(), "order differs from the baselines"
    x_train, y_train = make_tensors(use[use["split"] == "train"], features, R, L, H)
    x_val, y_val = make_tensors(use[use["split"] == "validation"], features, R, L, H)

    model = build_model(cfg)
    n_parameters = count_parameters(model)
    print(f"{n_parameters:,} learned numbers; {len(x_train)} training and {len(x_val)} validation examples")
    best, log = fit(model, (x_train, y_train), (x_val, y_val), tcfg, seed, checkpoint_dir() / f"transformer_seed{seed}.pt")
    np.save(forecast_dir() / "transformer.npy", predict(model, torch.cat([x_train, x_val]), tcfg["batch_size"]))
    log.to_csv(results_dir() / "train_log.csv", index=False)

    baselines = pd.read_csv(results_dir() / "scores.csv").set_index("method")["mean_nll"].round(3).to_dict()
    summary = {"seed": seed, "n_parameters": n_parameters, "n_train": len(x_train), "n_validation": len(x_val),
               "best_epoch": best["epoch"], "stopped_epoch": int(log["epoch"].iloc[-1]),
               "best_val_nll": round(best["val_nll"], 3), "baseline_val_nll": baselines}
    (results_dir() / "train_checks.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
