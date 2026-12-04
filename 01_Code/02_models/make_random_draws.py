"""Generate and save a random-search plan before any of its candidates are run.

Each search space is the model's row in VALIDATION_PLAN.md. Draws are sampled without replacement
from the full grid of listed values with a recorded seed, so the plan is fixed before any results
are seen and anyone can regenerate the same draws. Run cross_validate.py with --candidates-file
pointing at the saved file. An existing plan is never overwritten.

    python 01_Code/02_models/make_random_draws.py --space xgboost --draws 40 --out xgb_random
"""

import argparse
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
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
DRAWS_DIR = config.ROOT / "03_Results" / "search_plans"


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
    parser.add_argument("--space", choices=SEARCH_SPACES, required=True)
    parser.add_argument("--draws", type=int, required=True)
    parser.add_argument("--seed", type=int, default=config.RANDOM_STATE)
    parser.add_argument("--out", required=True, help="Plan name; saved as 03_Results/search_plans/<out>.json.")
    args = parser.parse_args()
    space = SEARCH_SPACES[args.space]
    plan = {
        "space": args.space, "seed": args.seed, "draws": args.draws,
        "grid_size": int(np.prod([len(values) for values in space.values()])),
        "search_space": space,
        "candidates": random_draws(space, args.draws, args.seed),
    }
    DRAWS_DIR.mkdir(parents=True, exist_ok=True)
    path = DRAWS_DIR / f"{args.out}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")
    print(f"Saved {args.draws} draws from {plan['grid_size']} settings to {path.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
