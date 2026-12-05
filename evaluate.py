"""
evaluate.py: score one run (or a zero-shot model) on the test or validation split.

Writes results/<run>/<split>_predictions.jsonl (one line per item) and
results/<run>/<split>_summary.json (accuracy, bootstrap 95% CI, in- vs out-of-domain).
"""

import json
import os

import numpy as np

import config
from data import read_jsonl, run_name, write_json, write_jsonl
from model import load_model, predict


def bootstrap_ci(correct, indices):
    """95% CI of the mean of a 0/1 array, using pre-drawn resampling indices (shape: samples x items)."""
    means = np.asarray(correct, dtype=float)[indices].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(model_nickname, n, seed, split="test", limit=None, learning_rate=config.LEARNING_RATE):
    name = run_name(model_nickname, n, seed, learning_rate)
    adapter = None if n == 0 else os.path.join(config.CHECKPOINT_DIR, name, "best_adapter")
    examples = read_jsonl(os.path.join(config.DATA_DIR, split + ".jsonl"))[:limit]
    model, processor = load_model(model_nickname, adapter)
    results = predict(model, processor, examples)

    correct = [r["correct"] for r in results]
    indices = np.random.default_rng(0).integers(0, len(correct), size=(config.NUM_BOOTSTRAP, len(correct)))
    low, high = bootstrap_ci(correct, indices)
    summary = {"model": model_nickname, "n": n, "seed": seed, "split": split, "items": len(correct),
               "accuracy": float(np.mean(correct)), "ci_low": low, "ci_high": high,
               "parse_failures": sum(r["predicted"] is None for r in results) / len(results)}
    for subsplit in ["IDD", "app_unseen", "task_unseen", "category_unseen"]:   # in- vs out-of-domain
        subset = [r["correct"] for r in results if subsplit in r["test_subsplits"]]
        if subset:
            summary["accuracy_" + subsplit] = float(np.mean(subset))

    suffix = "" if limit is None else "_limit" + str(limit)
    write_jsonl(results, os.path.join(config.RESULTS_DIR, name, split + suffix + "_predictions.jsonl"))
    write_json(summary, os.path.join(config.RESULTS_DIR, name, split + suffix + "_summary.json"))
    print(json.dumps(summary, indent=2))
    return summary
