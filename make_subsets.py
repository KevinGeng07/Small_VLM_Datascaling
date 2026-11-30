"""
make_subsets.py

STEP 2 of the pipeline. Run this once after prepare_data.py.

What it does
------------
Reads data/train_pool.jsonl and writes one training file per data budget N:

    data/subsets/random_nested_dataseed1234/train_N100.jsonl
    data/subsets/random_nested_dataseed1234/train_N300.jsonl
    ...
    data/subsets/random_nested_dataseed1234/train_N10000.jsonl

The folder name records the subset STRATEGY and the DATA SEED, so subsets made
in different ways never overwrite each other.

The main strategy: "random_nested"
----------------------------------
1. Group the pool's steps by episode.
2. Shuffle the EPISODES with config.DATA_SEED.
3. Walk through the shuffled episodes, adding all their steps, until we have
   N steps. If the last episode would take us past N, we only keep the first
   few steps of it so the subset has exactly N steps.

Because every budget uses the SAME shuffled order and just stops at a
different point, the subsets are NESTED: train_N100 is the first 100 lines of
train_N300, which is the first 300 lines of train_N1000, and so on. This makes
the learning curves monotone in data rather than in sampling luck.

Adding a new strategy later
---------------------------
For a data-composition experiment you might want, for example:
    - "app_diverse"     : spread the N steps over as many apps as possible
    - "action_balanced" : roughly equal numbers of each action type
    - "narrow"          : all N steps from a few apps
To add one, write a function with the same inputs and output as
`make_random_nested_subsets` below, and add it to the SUBSET_STRATEGIES
dictionary at the bottom of the file. Then set config.SUBSET_STRATEGY (or pass
--strategy) to its name. Nothing else in the repo needs to change.

How to run
----------
    python make_subsets.py
    python make_subsets.py --data_seed 99        # a different random draw
"""

import argparse
import os
import random

import config
from data_utils import read_jsonl, write_jsonl


def parse_arguments():
    parser = argparse.ArgumentParser(description="Draw the training subsets for every data budget N.")
    parser.add_argument("--strategy", type=str, default=config.SUBSET_STRATEGY)
    parser.add_argument("--data_seed", type=int, default=config.DATA_SEED)
    return parser.parse_args()


def subset_folder_name(strategy, data_seed):
    """The folder that holds the subsets for one strategy + data seed."""
    return strategy + "_dataseed" + str(data_seed)


def subset_file_path(budget, strategy=None, data_seed=None):
    """
    Where the training file for budget N lives.
    train.py uses this function too, so the two scripts always agree.
    """
    if strategy is None:
        strategy = config.SUBSET_STRATEGY
    if data_seed is None:
        data_seed = config.DATA_SEED
    folder = os.path.join(config.SUBSETS_DIR, subset_folder_name(strategy, data_seed))
    return os.path.join(folder, "train_N" + str(budget) + ".jsonl")


def group_steps_by_episode(pool):
    """
    Return a dict {episode_id: [step, step, ...]} with steps in step order,
    plus the list of episode ids in the order they first appear in the pool.
    """
    steps_by_episode = {}
    episode_order = []
    for example in pool:
        episode_id = example["episode_id"]
        if episode_id not in steps_by_episode:
            steps_by_episode[episode_id] = []
            episode_order.append(episode_id)
        steps_by_episode[episode_id].append(example)

    for episode_id in steps_by_episode:
        steps_by_episode[episode_id].sort(key=lambda example: example["step_index"])

    return steps_by_episode, episode_order


# -----------------------------------------------------------------------------
# Strategy: random_nested (used for the main Experiment 1 curves)
# -----------------------------------------------------------------------------

def make_random_nested_subsets(pool, budgets, data_seed):
    """
    Inputs:
        pool      : list of step dicts (from train_pool.jsonl)
        budgets   : list of N values, e.g. [100, 300, 1000, 3000, 10000]
        data_seed : integer seed for the shuffle
    Output:
        dict {N: list of step dicts with exactly N steps}
    """
    steps_by_episode, episode_order = group_steps_by_episode(pool)

    # Shuffle the episodes (not the individual steps), with a private RNG.
    shuffled_episode_ids = list(episode_order)
    rng = random.Random(data_seed)
    rng.shuffle(shuffled_episode_ids)

    # Lay out all steps in this shuffled episode order, once.
    all_steps_in_order = []
    for episode_id in shuffled_episode_ids:
        all_steps_in_order.extend(steps_by_episode[episode_id])

    # Each budget is simply the first N steps of that single ordering.
    # This is what makes the subsets nested.
    subsets = {}
    for budget in budgets:
        if budget > len(all_steps_in_order):
            raise RuntimeError(
                "Budget N=" + str(budget) + " is larger than the pool (" + str(len(all_steps_in_order))
                + " steps). Increase config.TRAIN_POOL_EPISODES and re-run prepare_data.py."
            )
        subsets[budget] = all_steps_in_order[:budget]

    return subsets


# -----------------------------------------------------------------------------
# Register strategies here. The key is the name you put in
# config.SUBSET_STRATEGY; the value is the function that makes the subsets.
# -----------------------------------------------------------------------------
SUBSET_STRATEGIES = {
    "random_nested": make_random_nested_subsets,
    # "app_diverse": make_app_diverse_subsets,        # (to be written)
    # "action_balanced": make_action_balanced_subsets, # (to be written)
}


def check_subsets_are_nested(subsets):
    """Print whether each smaller subset is the beginning of the next larger one."""
    budgets = sorted(subsets.keys())
    for smaller, larger in zip(budgets[:-1], budgets[1:]):
        smaller_ids = [example["example_id"] for example in subsets[smaller]]
        larger_ids = [example["example_id"] for example in subsets[larger]]
        is_nested = larger_ids[: len(smaller_ids)] == smaller_ids
        print("  N=" + str(smaller) + " inside N=" + str(larger) + ":", is_nested)


def main():
    args = parse_arguments()

    if args.strategy not in SUBSET_STRATEGIES:
        raise ValueError(
            "Unknown strategy '" + args.strategy + "'. Known strategies: " + str(list(SUBSET_STRATEGIES.keys()))
        )

    pool_path = os.path.join(config.PROCESSED_DATA_DIR, "train_pool.jsonl")
    pool = read_jsonl(pool_path)
    print("Loaded", len(pool), "steps from", pool_path)

    make_subsets_function = SUBSET_STRATEGIES[args.strategy]
    subsets = make_subsets_function(pool, config.DATA_BUDGETS, args.data_seed)

    for budget in sorted(subsets.keys()):
        path = subset_file_path(budget, args.strategy, args.data_seed)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_jsonl(subsets[budget], path)
        number_of_episodes = len(set(example["episode_id"] for example in subsets[budget]))
        print("Wrote N=" + str(budget), "(" + str(number_of_episodes) + " episodes) to", path)

    print("Nesting check (only meaningful for nested strategies):")
    check_subsets_are_nested(subsets)


if __name__ == "__main__":
    main()
