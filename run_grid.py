"""
run_grid.py

STEP 5: launch the whole Experiment 1 grid with one command.

What it does
------------
Builds the list of jobs for Experiment 1 and runs them one after another by
calling the other scripts (train.py, evaluate.py, zero_shot_target.py) as
normal command-line programs. Each job is exactly the command you would type
yourself, and the command is printed before it runs.

The grid (with the default config):
    target    : Qwen3-VL 8B zero-shot on test  -> results/target_T.json
    zero-shot : each of the 3 models at N = 0 (free, no training)
    training  : 3 models x N in {100, 300, 1k, 3k, 10k}, 1 seed,
                plus 2 extra seeds at N = 100        -> 21 training runs
    testing   : evaluate.py on the test split for each trained run

Jobs whose output already exists are skipped, so you can stop the script and
start it again and it will carry on where it left off.

How to run
----------
    # see the full list of commands without running anything:
    python run_grid.py --dry_run

    # pipeline check: only the 256M model, smallest budget, one seed:
    python run_grid.py --models smolvlm-256m --budgets 100 --seeds 0

    # everything:
    python run_grid.py

    # only one stage:
    python run_grid.py --stage target
    python run_grid.py --stage zeroshot
    python run_grid.py --stage train --models qwen3vl-2b

    # learning-rate tuning at N = 1k on the VALIDATION split (do this once,
    # before the main grid, then put the best value in config.LEARNING_RATE):
    python run_grid.py --tune --models qwen3vl-2b

If you use a cluster (e.g. SLURM), run with --dry_run, copy the printed
commands into a job script, and submit them however you normally do.
"""

import argparse
import os
import subprocess
import sys

import config
import data_utils


# Learning rates tried in --tune mode. Edit freely.
TUNING_LEARNING_RATES = [5e-5, 1e-4, 2e-4, 5e-4]
TUNING_BUDGET = 1000


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run the Experiment 1 grid.")
    parser.add_argument("--models", nargs="+", default=config.EXPERIMENT_1_MODELS,
                        help="Model nicknames to include (default: all Experiment 1 models).")
    parser.add_argument("--budgets", nargs="+", type=int, default=config.DATA_BUDGETS,
                        help="Data budgets N to include (default: all).")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Force these training seeds for every budget (default: config.SEEDS_PER_BUDGET).")
    parser.add_argument("--stage", type=str, default="all", choices=["all", "target", "zeroshot", "train", "test"],
                        help="Which part of the grid to run.")
    parser.add_argument("--dry_run", action="store_true", help="Only print the commands.")
    parser.add_argument("--no_skip", action="store_true", help="Re-run jobs even if their output exists.")
    parser.add_argument("--tune", action="store_true",
                        help="Learning-rate sweep at N=1k (validation only), instead of the main grid.")
    return parser.parse_args()


def seeds_for_budget(budget, forced_seeds):
    """Which training seeds to run for a given budget."""
    if forced_seeds is not None:
        return forced_seeds
    if budget in config.SEEDS_PER_BUDGET:
        return config.SEEDS_PER_BUDGET[budget]
    return config.DEFAULT_SEEDS


def run_command(command, dry_run):
    """Print a command and (unless dry_run) run it. Stops the grid if it fails."""
    print()
    print(">>> " + " ".join(command))
    if dry_run:
        return
    # check=True raises an error if the command fails, so a broken run is
    # never silently skipped.
    subprocess.run(command, check=True)


def build_main_grid_jobs(args):
    """
    Build the list of jobs. Each job is a dict:
        {"description": ..., "command": [...], "done_marker": path or None}
    A job is skipped if its done_marker file already exists.
    """
    python = sys.executable  # the same Python that is running this script
    jobs = []

    # 1. The target T (Qwen3-VL 8B zero-shot).
    if args.stage in ["all", "target"]:
        jobs.append({
            "description": "target T: " + config.TARGET_MODEL + " zero-shot",
            "command": [python, "zero_shot_target.py"],
            "done_marker": os.path.join(config.RESULTS_DIR, "target_T.json"),
        })

    # 2. Zero-shot (N = 0) points for each Experiment 1 model.
    if args.stage in ["all", "zeroshot"]:
        for model in args.models:
            run_name = data_utils.make_zero_shot_run_name(model)
            jobs.append({
                "description": "zero-shot: " + model,
                "command": [python, "evaluate.py", "--model", model, "--split", "test"],
                "done_marker": os.path.join(data_utils.results_folder(run_name), "test_summary.json"),
            })

    # 3 and 4. Training runs and their test evaluations.
    # The loop order (model, then budget, then seed) means the 256M model's
    # runs all happen first, which is the cheap pipeline check.
    for model in args.models:
        for budget in args.budgets:
            for seed in seeds_for_budget(budget, args.seeds):
                run_name = data_utils.make_run_name(model, budget, seed)

                if args.stage in ["all", "train"]:
                    jobs.append({
                        "description": "train: " + run_name,
                        "command": [python, "train.py", "--model", model, "--budget", str(budget),
                                    "--seed", str(seed)],
                        "done_marker": os.path.join(data_utils.checkpoint_folder(run_name), "FINISHED"),
                    })

                if args.stage in ["all", "test"]:
                    jobs.append({
                        "description": "test: " + run_name,
                        "command": [python, "evaluate.py", "--model", model, "--run_name", run_name,
                                    "--split", "test"],
                        "done_marker": os.path.join(data_utils.results_folder(run_name), "test_summary.json"),
                    })

    return jobs


def build_tuning_jobs(args):
    """
    Learning-rate sweep at N = 1k, as in the proposal ("tuned once at N = 1k
    and frozen for all runs"). Each run is selected on validation and we then
    score it on the VALIDATION split only. The test set is not used.
    """
    python = sys.executable
    jobs = []
    for model in args.models:
        for learning_rate in TUNING_LEARNING_RATES:
            suffix = "_tune_lr" + format(learning_rate, "g")
            run_name = data_utils.make_run_name(model, TUNING_BUDGET, 0) + suffix
            jobs.append({
                "description": "tune train: " + run_name,
                "command": [python, "train.py", "--model", model, "--budget", str(TUNING_BUDGET), "--seed", "0",
                            "--learning_rate", str(learning_rate), "--run_name_suffix", suffix],
                "done_marker": os.path.join(data_utils.checkpoint_folder(run_name), "FINISHED"),
            })
            jobs.append({
                "description": "tune validate: " + run_name,
                "command": [python, "evaluate.py", "--model", model, "--run_name", run_name,
                            "--split", "validation"],
                "done_marker": os.path.join(data_utils.results_folder(run_name), "validation_summary.json"),
            })
    return jobs


def print_tuning_results(args):
    """After tuning, print validation accuracy per learning rate."""
    print()
    print("Tuning results (validation accuracy at N = " + str(TUNING_BUDGET) + "):")
    for model in args.models:
        for learning_rate in TUNING_LEARNING_RATES:
            suffix = "_tune_lr" + format(learning_rate, "g")
            run_name = data_utils.make_run_name(model, TUNING_BUDGET, 0) + suffix
            summary_path = os.path.join(data_utils.results_folder(run_name), "validation_summary.json")
            if os.path.exists(summary_path):
                accuracy = data_utils.read_json(summary_path)["accuracy"]
                print("  " + model + "  lr " + format(learning_rate, "g") + "  ->  " + format(accuracy, ".4f"))
            else:
                print("  " + model + "  lr " + format(learning_rate, "g") + "  ->  (not run yet)")
    print("Put the best learning rate into config.LEARNING_RATE before running the main grid.")


def main():
    args = parse_arguments()

    if args.tune:
        jobs = build_tuning_jobs(args)
    else:
        jobs = build_main_grid_jobs(args)

    print("The grid has", len(jobs), "jobs.")

    for job_number, job in enumerate(jobs):
        print()
        print("=" * 80)
        print("Job " + str(job_number + 1) + "/" + str(len(jobs)) + ": " + job["description"])

        already_done = job["done_marker"] is not None and os.path.exists(job["done_marker"])
        if already_done and not args.no_skip:
            print("Skipping (output already exists: " + job["done_marker"] + ")")
            continue

        run_command(job["command"], args.dry_run)

    if args.tune and not args.dry_run:
        print_tuning_results(args)


if __name__ == "__main__":
    main()
