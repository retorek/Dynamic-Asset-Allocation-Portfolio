"""Steps 8-9 (v2) — compare feature groups, search settings, choose the portfolio weight, run the experiments.

Everything uses train and validation examples only. Every configuration that is run is appended to
results/configs_tried_v2.csv, so the final report can state how many were tried.

Run one stage:  python -m pipeline.training.search groups | trials | rerun | lambda | experiments
"""
import copy
import json
import sys

import numpy as np
import pandas as pd

from pipeline.config import checkpoint_dir, load_config, results_dir
from pipeline.training.train import load_data, train_one, val_scores

TRIED = results_dir() / "configs_tried_v2.csv"
_DATA: dict = {}   # loaded tensors per feature set, so repeated runs do not reload


def data_for(cfg: dict) -> dict:
    """Tensors for the feature set in cfg, loaded once."""
    key = tuple(cfg["feature_set"])
    if key not in _DATA:
        _DATA.clear()
        _DATA[key] = load_data(cfg)
    return _DATA[key]


def with_settings(cfg: dict, model: dict | None = None, train: dict | None = None, feature_set: list | None = None) -> dict:
    """A copy of cfg with some settings replaced (width also moves the feed-forward size, as in the design)."""
    out = copy.deepcopy(cfg)
    out["model"].update(model or {})
    if model and "width" in model and "feed_forward" not in model:
        out["model"]["feed_forward"] = 2 * model["width"]
    out["train"].update(train or {})
    if feature_set:
        out["feature_set"] = feature_set
    return out


def run_seeds(cfg: dict, seeds: list[int], stage: str, tag: str, should_stop=None) -> dict:
    """Train one model per seed on cfg, score on validation, and record the configuration as tried."""
    data = data_for(cfg)
    runs = []
    for seed in seeds:
        run = train_one(cfg, data, seed, checkpoint_dir() / "search_tmp.pt", should_stop)
        run["scores"] = val_scores(cfg, data, run["tables"]["val"])
        runs.append(run)
    nll = [r["scores"]["val_nll"] for r in runs]
    out = {"stage": stage, "tag": tag, "n_seeds": len(seeds), "val_nll_mean": float(np.mean(nll)),
           "val_nll_spread": float(np.std(nll)), "best_epochs": [r["best"]["epoch"] for r in runs],
           "val_vol_uncapped": float(np.mean([r["scores"]["val_vol_uncapped"] for r in runs])),
           "val_vol_capped": float(np.mean([r["scores"]["val_vol_capped"] for r in runs])),
           "seconds": round(sum(r["seconds"] for r in runs), 1), "n_parameters": runs[0]["n_parameters"]}
    row = pd.DataFrame([{**out, "settings": json.dumps({"model": cfg["model"], "train": cfg["train"],
                                                         "feature_set": cfg["feature_set"]})}])
    row.to_csv(TRIED, mode="a", header=not TRIED.exists(), index=False)
    print(f"[{stage}] {tag}: val NLL {out['val_nll_mean']:.3f} ± {out['val_nll_spread']:.3f}, "
          f"vol uncapped {out['val_vol_uncapped']:.3f} capped {out['val_vol_capped']:.3f}")
    return out


def seeds_of(cfg: dict, n: int) -> list[int]:
    """Consecutive seeds starting at the config seed."""
    return [cfg["seed"] + k for k in range(n)]


def stage_groups(cfg: dict) -> None:
    """Step 8: base only, base + correlation, all groups, 3 seeds each."""
    sets = {"a_base": ["base"], "b_base+correlation": ["base", "correlation"], "c_all": ["base", "correlation", "stress"]}
    rows = [run_seeds(with_settings(cfg, feature_set=s), seeds_of(cfg, cfg["search"]["rerun_seeds"]), "groups", tag)
            for tag, s in sets.items()]
    pd.DataFrame(rows).to_csv(results_dir() / "feature_groups_v2.csv", index=False)


def sample_trials(cfg: dict) -> list[dict]:
    """Distinct random combinations of the searched settings."""
    s = cfg["search"]
    grid = [{"width": w, "dropout": d, "lr": lr, "weight_decay": wd}
            for w in s["width"] for d in s["dropout"] for lr in s["lr"] for wd in s["weight_decay"]]
    pick = np.random.default_rng(cfg["seed"]).choice(len(grid), size=s["n_trials"], replace=False)
    return [grid[k] for k in pick]


def trial_cfg(cfg: dict, t: dict) -> dict:
    """cfg with one trial's settings."""
    return with_settings(cfg, {"width": t["width"], "dropout": t["dropout"]}, {"lr": t["lr"], "weight_decay": t["weight_decay"]})


def stage_trials(cfg: dict) -> None:
    """Step 9.1: random search, one seed each; prune a trial that is worse than the median at the prune epoch."""
    k, history, rows = cfg["search"]["prune_epoch"], [], []
    for n, t in enumerate(sample_trials(cfg)):
        pruned = []

        def should_stop(epoch, best_val, pruned=pruned):
            if epoch != k:
                return False
            worse = len(history) >= 3 and best_val > np.median(history)
            history.append(best_val)
            pruned.append(worse)
            return worse

        r = run_seeds(trial_cfg(cfg, t), [cfg["seed"]], "trials", f"trial{n}", should_stop)
        rows.append({"trial": n, **t, "best_val_nll": r["val_nll_mean"], "best_epoch": r["best_epochs"][0],
                     "pruned": bool(pruned and pruned[0]), "seconds": r["seconds"]})
        pd.DataFrame(rows).to_csv(results_dir() / "search_v2.csv", index=False)


def stage_rerun(cfg: dict) -> None:
    """Step 9.2: rerun the best trials with several seeds; choose by mean + spread_weight x spread."""
    s = cfg["search"]
    trials = pd.read_csv(results_dir() / "search_v2.csv")
    top = trials[~trials["pruned"]].nsmallest(s["top_k"], "best_val_nll")
    rows = []
    for t in top.itertuples():
        r = run_seeds(trial_cfg(cfg, t._asdict()), seeds_of(cfg, s["rerun_seeds"]), "rerun", f"trial{t.trial}")
        rows.append({"trial": t.trial, "width": t.width, "dropout": t.dropout, "lr": t.lr, "weight_decay": t.weight_decay,
                     "val_nll_mean": r["val_nll_mean"], "val_nll_spread": r["val_nll_spread"],
                     "score": r["val_nll_mean"] + s["spread_weight"] * r["val_nll_spread"]})
    table = pd.DataFrame(rows).sort_values("score")
    table.to_csv(results_dir() / "search_rerun_v2.csv", index=False)
    best = table.iloc[0]
    chosen = {"width": int(best.width), "dropout": float(best.dropout), "lr": float(best.lr),
              "weight_decay": float(best.weight_decay), "trial": int(best.trial)}
    (results_dir() / "chosen_v2.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print("chosen:", chosen)


def chosen_cfg(cfg: dict) -> dict:
    """cfg with the settings chosen by the rerun stage (and later stages' decisions, if made)."""
    c = json.loads((results_dir() / "chosen_v2.json").read_text(encoding="utf-8"))
    out = trial_cfg(cfg, c)
    out["train"]["portfolio_weight"] = c.get("portfolio_weight", out["train"]["portfolio_weight"])
    return out


def stage_lambda(cfg: dict) -> None:
    """Step 9.3: portfolio weight, chosen by validation min-variance volatility (uncapped); flag a worse NLL."""
    base = chosen_cfg(cfg)
    rows = [run_seeds(with_settings(base, train={"portfolio_weight": w}), seeds_of(cfg, cfg["search"]["rerun_seeds"]),
                      "lambda", f"lambda={w}") | {"portfolio_weight": w} for w in cfg["search"]["portfolio_weights"]]
    table = pd.DataFrame(rows)
    table.to_csv(results_dir() / "search_lambda_v2.csv", index=False)
    best = table.loc[table["val_vol_uncapped"].idxmin()]
    worse = best["val_nll_mean"] - table.loc[table["portfolio_weight"] == 0, "val_nll_mean"].iloc[0]
    print(f"lowest uncapped volatility at lambda={best['portfolio_weight']}; NLL change vs lambda=0: {worse:+.3f}")
    if worse > 0.1:
        print("NLL worse by more than 0.1: STOP and report to the owner (nothing saved to chosen_v2.json).")
        return
    c = json.loads((results_dir() / "chosen_v2.json").read_text(encoding="utf-8"))
    (results_dir() / "chosen_v2.json").write_text(json.dumps({**c, "portfolio_weight": float(best["portfolio_weight"])}, indent=2), encoding="utf-8")


def stage_experiments(cfg: dict) -> None:
    """Step 9.4: volatility rescaling, GRU time reader and fund identity, each against the chosen model."""
    base = chosen_cfg(cfg)
    vol = {**cfg["train"]["vol_rescale"], "enabled": True}
    variants = {"chosen": base, "vol_rescale": with_settings(base, train={"vol_rescale": vol}),
                "gru": with_settings(base, {"time_reader": "gru"}), "fund_identity": with_settings(base, {"fund_identity": True})}
    rows = [run_seeds(c, seeds_of(cfg, cfg["search"]["rerun_seeds"]), "experiments", tag) for tag, c in variants.items()]
    pd.DataFrame(rows).to_csv(results_dir() / "experiments_v2.csv", index=False)


STAGES = {"groups": stage_groups, "trials": stage_trials, "rerun": stage_rerun,
          "lambda": stage_lambda, "experiments": stage_experiments}


def main() -> None:
    STAGES[sys.argv[1]](load_config())
    print("configurations tried so far:", len(pd.read_csv(TRIED)))


if __name__ == "__main__":
    main()
