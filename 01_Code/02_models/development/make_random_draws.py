"""Generate and save a search plan before any of its candidates are run.

Two kinds of plan, both from the model's row in VALIDATION_PLAN.md:

- Random search (Stage 2): draws sampled without replacement from the full grid of listed values
  with a recorded seed.
- Refinement (Stage 3): a small grid over the hyperparameters that mattered, plus one-at-a-time
  changes for the rest, all around the Stage 2 winner.

Either way the plan is fixed before any results are seen. Run cross_validate.py with
--candidates-file pointing at the saved file. An existing plan is never overwritten.

    python 01_Code/02_models/development/make_random_draws.py --space xgboost --draws 40 --out xgb_random
    python 01_Code/02_models/development/make_random_draws.py --refine xgboost --out xgb_refine
"""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from xg_utils import config

SEARCH_SPACES = {
    # VALIDATION_PLAN.md, gradient boosting row, Stage 2.
    "xgboost": {
        "learning_rate": [0.02, 0.05, 0.1],
        "max_depth": [3, 4, 6],
        "min_child_weight": [1, 10, 50],
        "subsample": [0.7, 1.0],
        "colsample_bytree": [0.7, 1.0],
        "gamma": [0, 1, 5],
        "reg_lambda": [1, 10],
    },
}
REFINE_PLANS = {
    # VALIDATION_PLAN.md, gradient boosting row, Stage 3: around xgb_random draw_27.
    "xgboost": {
        "base": {"learning_rate": 0.02, "max_depth": 4, "min_child_weight": 1, "subsample": 0.7,
                 "colsample_bytree": 1.0, "gamma": 1, "reg_lambda": 1},
        # Learning rate and subsample sat at the edge of Stage 2, and gamma=5 hurt. They can interact.
        "grid": {"learning_rate": [0.01, 0.02], "subsample": [0.5, 0.7], "gamma": [0.5, 1, 2]},
        # Depth and minimum child weight showed little effect, so fill one gap each.
        "one_at_a_time": [{"max_depth": 5}, {"min_child_weight": 5}],
        # A smaller learning rate needs more trees than the default limit allows.
        "tree_limit": {"learning_rate": 0.01, "n_estimators": 4000},
    },
}
DRAWS_DIR = config.ROOT / "03_Results" / "search_plans"


def _label(setting):
    return "_".join(f"{name}={value}" for name, value in setting.items())


def refine_candidates(plan):
    """Return the grid around the base setting plus the one-at-a-time changes, named by what changed."""
    base, grid = plan["base"], plan["grid"]
    changes = [dict(zip(grid, values)) for values in product(*grid.values())] + plan["one_at_a_time"]
    candidates = {}
    for change in changes:
        setting = {**base, **change}
        limit = plan.get("tree_limit")
        if limit and setting["learning_rate"] == limit["learning_rate"]:
            setting["n_estimators"] = limit["n_estimators"]
        candidates[_label(change)] = setting
    return candidates


def random_draws(space, draws, seed):
    """Return `draws` distinct settings sampled uniformly from the grid of listed values."""
    names = list(space)
    grid = list(product(*(space[name] for name in names)))
    if draws > len(grid):
        raise ValueError(f"Asked for {draws} draws from a grid of {len(grid)} settings.")
    picks = np.random.default_rng(seed).choice(len(grid), size=draws, replace=False)
    return {f"draw_{i:02d}": dict(zip(names, grid[pick])) for i, pick in enumerate(picks, start=1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--space", choices=SEARCH_SPACES, help="Random search over this model's space.")
    kind.add_argument("--refine", choices=REFINE_PLANS, help="Refinement plan for this model.")
    parser.add_argument("--draws", type=int, help="Number of random draws (random search only).")
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    parser.add_argument("--out", required=True, help="Plan name; saved as 03_Results/search_plans/<out>.json.")
    args = parser.parse_args()
    if args.space:
        if args.draws is None:
            parser.error("--space needs --draws.")
        space = SEARCH_SPACES[args.space]
        plan = {
            "space": args.space, "seed": args.seed, "draws": args.draws,
            "grid_size": int(np.prod([len(values) for values in space.values()])),
            "search_space": space,
            "candidates": random_draws(space, args.draws, args.seed),
        }
    else:
        refine = REFINE_PLANS[args.refine]
        plan = {"refine": args.refine, **refine, "candidates": refine_candidates(refine)}
    DRAWS_DIR.mkdir(parents=True, exist_ok=True)
    path = DRAWS_DIR / f"{args.out}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")
    print(f"Saved {len(plan['candidates'])} candidates to {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
