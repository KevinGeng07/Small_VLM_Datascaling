"""
stats.py

Simple statistics helpers:

  - bootstrap confidence intervals over TEST ITEMS (the proposal's error bars)
  - fitting the curve  accuracy = a + b * log10(N)
  - solving that curve for N*, the budget where accuracy reaches the target T

Everything here uses plain NumPy.

What is a bootstrap over test items?
------------------------------------
We have one 0/1 score per test item (1 = correct). The accuracy is the mean.
To get an error bar, we pretend the test set is a sample from a bigger
population: we draw a new "test set" of the same size by picking items AT
RANDOM WITH REPLACEMENT, compute the accuracy on it, and repeat this many
times (e.g. 10,000). The middle 95% of those accuracies is the 95% CI.

When two runs are scored on the SAME test items, we resample the same item
indices for both, which gives a PAIRED comparison.
"""

import math

import numpy as np

import config


def make_bootstrap_indices(number_of_items, number_of_samples=None, seed=None):
    """
    Return a 2D array of shape (number_of_samples, number_of_items).
    Each row is one bootstrap "test set": item indices drawn with replacement.
    Using the same indices for several runs gives paired comparisons.
    """
    if number_of_samples is None:
        number_of_samples = config.NUM_BOOTSTRAP_SAMPLES
    if seed is None:
        seed = config.BOOTSTRAP_SEED
    rng = np.random.default_rng(seed)
    return rng.integers(low=0, high=number_of_items, size=(number_of_samples, number_of_items))


def bootstrap_accuracy_ci(correct_list, confidence=0.95, bootstrap_indices=None):
    """
    Accuracy and its bootstrap confidence interval.

    `correct_list` is a list of 0/1 (or True/False) values, one per test item.
    Returns a dict: {"accuracy": ..., "ci_low": ..., "ci_high": ...}
    """
    correct_array = np.array(correct_list, dtype=np.float64)
    number_of_items = len(correct_array)

    if number_of_items == 0:
        return {"accuracy": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    if bootstrap_indices is None:
        bootstrap_indices = make_bootstrap_indices(number_of_items)

    # correct_array[bootstrap_indices] has shape (samples, items).
    # Taking the mean of each row gives one accuracy per bootstrap sample.
    bootstrap_accuracies = correct_array[bootstrap_indices].mean(axis=1)

    lower_percent = (1.0 - confidence) / 2.0 * 100.0
    upper_percent = 100.0 - lower_percent

    return {
        "accuracy": float(correct_array.mean()),
        "ci_low": float(np.percentile(bootstrap_accuracies, lower_percent)),
        "ci_high": float(np.percentile(bootstrap_accuracies, upper_percent)),
    }


def fit_log_linear_curve(budgets, accuracies):
    """
    Fit accuracy = a + b * log10(N) by ordinary least squares.

    `budgets` and `accuracies` are lists of the same length (N > 0 only).
    Returns (a, b).

    This is the simple curve form from the proposal (accuracy grows roughly
    log-linearly in N). If you pre-register a different form, change it here.
    """
    x = np.log10(np.array(budgets, dtype=np.float64))
    y = np.array(accuracies, dtype=np.float64)
    # np.polyfit with degree 1 returns [slope, intercept].
    slope, intercept = np.polyfit(x, y, deg=1)
    return float(intercept), float(slope)


def solve_for_budget(intercept, slope, target):
    """
    Solve  target = intercept + slope * log10(N)  for N.
    Returns N* as a float, or math.inf if the curve never reaches the target
    (a flat or decreasing curve that starts below the target).
    """
    if slope <= 0:
        if intercept >= target:
            return 0.0
        return math.inf
    return float(10.0 ** ((target - intercept) / slope))
