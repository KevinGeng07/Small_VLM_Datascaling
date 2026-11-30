"""
zero_shot_target.py

Sets the TARGET T, before any training run.

T is the zero-shot score of the larger reference model (Qwen3-VL 8B,
config.TARGET_MODEL) on the same test split. No fine-tuning is needed.

This script:
  1. Evaluates config.TARGET_MODEL zero-shot on the test split
     (using evaluate.run_evaluation, so the prompt and scoring are identical
     to every other run).
  2. Writes results/target_T.json with T and its bootstrap 95% CI.

The proposal says T is fixed (and pre-registered) before training, so run
this first and commit the number before looking at any fine-tuning results.

How to run
----------
    python zero_shot_target.py
    python zero_shot_target.py --limit 50     # quick smoke test (does NOT write target_T.json)
"""

import argparse
import datetime
import os

import config
import data_utils
import evaluate


def parse_arguments():
    parser = argparse.ArgumentParser(description="Compute the target T = zero-shot score of the reference model.")
    parser.add_argument("--limit", type=int, default=None, help="Only use the first N test items (smoke test).")
    parser.add_argument("--batch_size", type=int, default=config.EVAL_BATCH_SIZE)
    return parser.parse_args()


def main():
    args = parse_arguments()

    summary = evaluate.run_evaluation(
        model_nickname=config.TARGET_MODEL,
        run_name=None,           # None = zero-shot, no adapter
        split="test",
        limit=args.limit,
        batch_size=args.batch_size,
    )

    if args.limit is not None:
        print("This was a smoke test on", args.limit, "items, so target_T.json was NOT written.")
        return

    target = {
        "T": summary["accuracy"],
        "ci_low": summary["ci_low"],
        "ci_high": summary["ci_high"],
        "reference_model": config.TARGET_MODEL,
        "reference_model_id": config.MODEL_IDS[config.TARGET_MODEL],
        "number_of_test_items": summary["number_of_items"],
        "instruction_level": config.INSTRUCTION_LEVEL,
        "click_distance_threshold": config.CLICK_DISTANCE_THRESHOLD,
        "computed_on": datetime.date.today().isoformat(),
    }
    target_path = os.path.join(config.RESULTS_DIR, "target_T.json")
    data_utils.write_json(target, target_path)
    print("Target T =", format(target["T"], ".4f"), "written to", target_path)


if __name__ == "__main__":
    main()
