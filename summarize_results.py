"""
summarize_results.py

STEP 6: turn all the test results into a table, a plot, and N* estimates.

What it does
------------
1. Reads results/<run>/test_predictions.jsonl for every finished run, and
   results/target_T.json.
2. Writes results/experiment1_table.csv: one row per (model, N, seed) with
   accuracy and bootstrap 95% CI, plus seed-averaged rows.
3. For each model, fits  accuracy = a + b * log10(N)  on the seed-averaged
   points (N > 0) and solves for N*, the budget where the curve reaches T.
   The 95% CI for N* comes from a PAIRED bootstrap over test items: in each
   bootstrap sample we resample the same test items for every run (and for the
   8B reference model), recompute every accuracy, re-average seeds, refit the
   curve and re-solve for N*. "Never reaches T" is a valid answer (inf).
4. Saves results/experiment1_curves.png (accuracy vs N, log x-axis, with T).

How to run
----------
    python summarize_results.py
"""

import csv
import glob
import math
import os

import numpy as np

import config
import data_utils
import stats


def load_test_correctness(run_name):
    """
    Load a run's test predictions as a dict {example_id: 1 or 0}.
    Returns None if the run has no test predictions yet.
    """
    path = os.path.join(data_utils.results_folder(run_name), "test_predictions.jsonl")
    if not os.path.exists(path):
        return None
    predictions = data_utils.read_jsonl(path)
    correctness = {}
    for p in predictions:
        correctness[p["example_id"]] = 1 if p["correct"] else 0
    return correctness


def find_runs():
    """
    Find all evaluated runs and work out (model, budget, seed) for each.
    Returns a list of dicts.
    """
    runs = []
    for model in config.EXPERIMENT_1_MODELS:
        # Zero-shot point (N = 0).
        zero_shot_name = data_utils.make_zero_shot_run_name(model)
        if os.path.exists(os.path.join(data_utils.results_folder(zero_shot_name), "test_predictions.jsonl")):
            runs.append({"model": model, "budget": 0, "seed": 0, "run_name": zero_shot_name})

        # Fine-tuned points.
        for budget in config.DATA_BUDGETS:
            # The seed is the only part of the run name we do not know, so we
            # look for every seed that has results.
            pattern_name = data_utils.make_run_name(model, budget, 999999).replace("999999", "*")
            for folder in sorted(glob.glob(os.path.join(config.RESULTS_DIR, pattern_name))):
                run_name = os.path.basename(folder)
                if not os.path.exists(os.path.join(folder, "test_predictions.jsonl")):
                    continue
                # Pull the seed number out of "..._seed<k>_..."
                seed_text = run_name.split("_seed")[1].split("_")[0]
                runs.append({"model": model, "budget": budget, "seed": int(seed_text), "run_name": run_name})
    return runs


def main():
    runs = find_runs()
    if len(runs) == 0:
        print("No evaluated runs found in", config.RESULTS_DIR)
        return
    print("Found", len(runs), "evaluated runs.")

    # ---- Load the target T and its per-item correctness ---------------------
    target_path = os.path.join(config.RESULTS_DIR, "target_T.json")
    target_correctness = load_test_correctness(data_utils.make_zero_shot_run_name(config.TARGET_MODEL))
    if os.path.exists(target_path):
        target_value = data_utils.read_json(target_path)["T"]
        print("Target T =", format(target_value, ".4f"))
    else:
        target_value = None
        print("No target_T.json yet; N* will not be computed.")

    # ---- Align every run on the same list of test items ---------------------
    # We use the test items present in ALL runs, in a fixed order, so the
    # bootstrap can resample the same items for every run (paired bootstrap).
    for run in runs:
        run["correctness"] = load_test_correctness(run["run_name"])

    common_ids = set(runs[0]["correctness"].keys())
    for run in runs[1:]:
        common_ids = common_ids & set(run["correctness"].keys())
    if target_correctness is not None:
        common_ids = common_ids & set(target_correctness.keys())
    common_ids = sorted(common_ids)
    print("Test items shared by all runs:", len(common_ids))

    for run in runs:
        run["correct_array"] = np.array([run["correctness"][i] for i in common_ids], dtype=np.float64)

    bootstrap_indices = stats.make_bootstrap_indices(len(common_ids))

    # ---- Table: one row per run ---------------------------------------------
    table_rows = []
    for run in runs:
        result = stats.bootstrap_accuracy_ci(run["correct_array"], bootstrap_indices=bootstrap_indices)
        table_rows.append({
            "model": run["model"], "N": run["budget"], "seed": run["seed"],
            "accuracy": result["accuracy"], "ci_low": result["ci_low"], "ci_high": result["ci_high"],
        })

    # ---- Seed-averaged points per (model, N) ---------------------------------
    # For each (model, N) we average the 0/1 arrays over seeds, item by item.
    # Averaging item-by-item (rather than averaging accuracies) lets the same
    # bootstrap indices give seed-averaged bootstrap accuracies directly.
    averaged = {}  # (model, N) -> averaged per-item array
    for model in config.EXPERIMENT_1_MODELS:
        for budget in [0] + config.DATA_BUDGETS:
            arrays = [run["correct_array"] for run in runs if run["model"] == model and run["budget"] == budget]
            if len(arrays) > 0:
                averaged[(model, budget)] = np.mean(np.stack(arrays), axis=0)

    for (model, budget), array in sorted(averaged.items()):
        result = stats.bootstrap_accuracy_ci(array, bootstrap_indices=bootstrap_indices)
        number_of_seeds = len([run for run in runs if run["model"] == model and run["budget"] == budget])
        table_rows.append({
            "model": model, "N": budget, "seed": "mean of " + str(number_of_seeds),
            "accuracy": result["accuracy"], "ci_low": result["ci_low"], "ci_high": result["ci_high"],
        })

    table_path = os.path.join(config.RESULTS_DIR, "experiment1_table.csv")
    with open(table_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "N", "seed", "accuracy", "ci_low", "ci_high"])
        writer.writeheader()
        for row in table_rows:
            writer.writerow(row)
    print("Wrote", table_path)

    # ---- Curve fit and N* with a paired bootstrap ----------------------------
    n_star_rows = []
    if target_value is not None and target_correctness is not None:
        target_array = np.array([target_correctness[i] for i in common_ids], dtype=np.float64)
        # Bootstrap T on the same resampled items.
        bootstrap_targets = target_array[bootstrap_indices].mean(axis=1)

        for model in config.EXPERIMENT_1_MODELS:
            budgets = [b for b in config.DATA_BUDGETS if (model, b) in averaged]
            if len(budgets) < 2:
                continue  # need at least two points to fit a line

            # Point estimate.
            accuracies = [float(averaged[(model, b)].mean()) for b in budgets]
            intercept, slope = stats.fit_log_linear_curve(budgets, accuracies)
            n_star = stats.solve_for_budget(intercept, slope, float(target_array.mean()))

            # Bootstrap: refit on every resampled test set.
            bootstrap_n_stars = []
            for sample_number in range(bootstrap_indices.shape[0]):
                indices = bootstrap_indices[sample_number]
                sample_accuracies = [float(averaged[(model, b)][indices].mean()) for b in budgets]
                sample_intercept, sample_slope = stats.fit_log_linear_curve(budgets, sample_accuracies)
                bootstrap_n_stars.append(
                    stats.solve_for_budget(sample_intercept, sample_slope, float(bootstrap_targets[sample_number]))
                )
            bootstrap_n_stars = np.array(bootstrap_n_stars)

            # np.percentile handles inf values correctly (they sort last).
            n_star_low = float(np.percentile(bootstrap_n_stars, 2.5))
            n_star_high = float(np.percentile(bootstrap_n_stars, 97.5))
            fraction_never = float(np.mean(np.isinf(bootstrap_n_stars)))

            # Flag extrapolation beyond the largest budget we trained on.
            extrapolated = (not math.isinf(n_star)) and n_star > max(budgets)

            n_star_rows.append({
                "model": model,
                "fit_intercept": intercept,
                "fit_slope_per_decade": slope,
                "N_star": n_star,
                "N_star_ci_low": n_star_low,
                "N_star_ci_high": n_star_high,
                "fraction_of_bootstraps_never_reaching_T": fraction_never,
                "extrapolated_beyond_largest_N": extrapolated,
            })
            print(model + ": N* = " + format(n_star, ".0f") + "  (95% CI " + format(n_star_low, ".0f")
                  + " to " + format(n_star_high, ".0f") + ")" + ("  [extrapolated]" if extrapolated else ""))

        n_star_path = os.path.join(config.RESULTS_DIR, "experiment1_n_star.csv")
        if len(n_star_rows) > 0:
            with open(n_star_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(n_star_rows[0].keys()))
                writer.writeheader()
                for row in n_star_rows:
                    writer.writerow(row)
            print("Wrote", n_star_path)

    # ---- Plot ----------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")  # draw to a file, no window needed
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 4.5))
    for model in config.EXPERIMENT_1_MODELS:
        budgets = [b for b in config.DATA_BUDGETS if (model, b) in averaged]
        if len(budgets) == 0:
            continue
        means = []
        lows = []
        highs = []
        for b in budgets:
            result = stats.bootstrap_accuracy_ci(averaged[(model, b)], bootstrap_indices=bootstrap_indices)
            means.append(result["accuracy"])
            lows.append(result["accuracy"] - result["ci_low"])
            highs.append(result["ci_high"] - result["accuracy"])
        axis.errorbar(budgets, means, yerr=[lows, highs], marker="o", capsize=3, label=model)

    if target_value is not None:
        axis.axhline(target_value, linestyle="--", color="gray", label="T (" + config.TARGET_MODEL + " zero-shot)")

    axis.set_xscale("log")
    axis.set_xlabel("N (real labeled training steps)")
    axis.set_ylabel("Step accuracy on test")
    axis.set_title("Experiment 1: accuracy vs real data")
    axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    plot_path = os.path.join(config.RESULTS_DIR, "experiment1_curves.png")
    figure.savefig(plot_path, dpi=150)
    print("Wrote", plot_path)


if __name__ == "__main__":
    main()
