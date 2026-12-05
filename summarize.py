"""
summarize.py: turn all test results into a table, a plot, and N* per model.

N* = the data budget where the fitted curve  accuracy = a + b * log10(N)  reaches T.
"""

import math
import os

import numpy as np

import config
from data import read_jsonl, run_name
from evaluate import bootstrap_ci


def summarize():
    """
    Fits accuracy = a + b * log10(N) to each model's seed-averaged points and solves for
    N* = 10 ** ((T - a) / b). The 95% CI comes from a paired bootstrap: every bootstrap sample
    resamples the SAME test items for every run and for T, then refits. inf = never reaches T.
    """
    def correctness(name):
        path = os.path.join(config.RESULTS_DIR, name, "test_predictions.jsonl")
        return {r["example_id"]: float(r["correct"]) for r in read_jsonl(path)} if os.path.exists(path) else None

    target = correctness(run_name(config.TARGET_MODEL, 0, 0))
    runs = {}   # (model, n) -> list of per-item dicts (one per seed)
    for model in config.TRAINED_MODELS:
        for n in [0] + config.BUDGETS:
            for seed in ([0] if n == 0 else config.SEEDS.get(n, [0])):
                c = correctness(run_name(model, n, seed))
                if c is not None:
                    runs.setdefault((model, n), []).append(c)
    if not runs:
        print("no results yet")
        return

    items = sorted(set.intersection(*[set(c) for seeds in runs.values() for c in seeds]
                                    + ([set(target)] if target else [])))
    indices = np.random.default_rng(0).integers(0, len(items), size=(config.NUM_BOOTSTRAP, len(items)))
    # Per (model, n): average over seeds item by item, so one resample gives the seed-mean accuracy.
    points = {key: np.mean([[c[i] for i in items] for c in seeds], axis=0) for key, seeds in runs.items()}

    rows = ["model,N,seeds,accuracy,ci_low,ci_high"]
    for (model, n), values in sorted(points.items()):
        low, high = bootstrap_ci(values, indices)
        rows.append(f"{model},{n},{len(runs[(model, n)])},{values.mean():.4f},{low:.4f},{high:.4f}")

    def n_star(accuracies, budgets, t):
        slope, intercept = np.polyfit(np.log10(budgets), accuracies, 1)
        if slope <= 0:
            return 0.0 if intercept >= t else math.inf
        exponent = (t - intercept) / slope
        return math.inf if exponent > 12 else 10 ** exponent   # beyond 10^12 steps = never

    if target:
        t_values = np.array([target[i] for i in items])
        rows += ["", "model,N_star,ci_low,ci_high,T"]
        for model in config.TRAINED_MODELS:
            budgets = [n for n in config.BUDGETS if (model, n) in points]
            if len(budgets) < 2:
                continue
            estimate = n_star([points[(model, n)].mean() for n in budgets], budgets, t_values.mean())
            samples = [n_star([points[(model, n)][idx].mean() for n in budgets], budgets, t_values[idx].mean())
                       for idx in indices]
            # method="nearest" keeps inf (never reaches T) as a valid percentile instead of nan.
            low = np.percentile(samples, 2.5, method="nearest")
            high = np.percentile(samples, 97.5, method="nearest")
            rows.append(f"{model},{estimate:.0f},{low:.0f},{high:.0f},{t_values.mean():.4f}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, "experiment1.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for model in config.TRAINED_MODELS:
        budgets = [n for n in config.BUDGETS if (model, n) in points]
        if budgets:
            means = [points[(model, n)].mean() for n in budgets]
            cis = [bootstrap_ci(points[(model, n)], indices) for n in budgets]
            plt.errorbar(budgets, means, yerr=[[m - c[0] for m, c in zip(means, cis)],
                                               [c[1] - m for m, c in zip(means, cis)]], marker="o", capsize=3, label=model)
    if target:
        plt.axhline(t_values.mean(), linestyle="--", color="gray", label="T (" + config.TARGET_MODEL + " zero-shot)")
    plt.xscale("log")
    plt.xlabel("N (real training steps)")
    plt.ylabel("test step accuracy")
    plt.legend()
    plt.savefig(os.path.join(config.RESULTS_DIR, "experiment1.png"), dpi=150)
    print("wrote results/experiment1.csv and results/experiment1.png")
