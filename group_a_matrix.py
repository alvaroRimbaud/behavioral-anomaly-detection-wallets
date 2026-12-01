"""Validate Actions inputs and emit the experiment/seed job matrix."""
import argparse
from itertools import product
import json
import os
import re

from group_a_protocol import CONFIGS, MODELS, SEEDS


def choices(value, valid, label):
    items = [part.strip() for part in value.split(",")] if value else [str(x) for x in valid]
    if len(set(items)) != len(items) or not set(items) <= {str(x) for x in valid}:
        raise ValueError(f"Invalid {label}: {items}; allowed: {list(valid)}")
    return items


def matrix(experiments, seeds, models, configs, levels, smoke):
    experiments = choices(experiments, CONFIGS, "experiments")
    seeds = choices(seeds or ("42" if smoke else ""), SEEDS, "seeds")
    models = choices(models, MODELS, "models")
    a1_names = [name for e, names in CONFIGS.items() if e != "a2" for name in names]
    a1 = set(choices(configs, a1_names, "A1 configurations"))
    a2 = {f"b{level}" for level in choices(levels, (0, 1, 2, 5, 10, 20), "contamination")}
    jobs = []
    for experiment, seed in product(experiments, seeds):
        selected = [x for x in CONFIGS[experiment] if x in (a2 if experiment == "a2" else a1)]
        if selected:
            jobs.append({
                "experiment": experiment, "seed": int(seed),
                "models": " ".join(models), "configs": " ".join(selected),
                "key": "-".join(selected + models),
            })
    if not jobs:
        raise ValueError("No experiment/seed jobs selected")
    return {"include": jobs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("experiments", "seeds", "models", "configs", "levels", "prior-runs"):
        parser.add_argument(f"--{arg}", default="")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.prior_runs and not re.fullmatch(r"[0-9]+(,[0-9]+)*", args.prior_runs):
        parser.error("Prior run IDs must be comma-separated integers")
    result = matrix(args.experiments, args.seeds, args.models, args.configs, args.levels, args.smoke)
    if path := os.getenv("GITHUB_OUTPUT"):
        with open(path, "a") as stream:
            print(f"matrix={json.dumps(result, separators=(',', ':'))}", file=stream)
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
