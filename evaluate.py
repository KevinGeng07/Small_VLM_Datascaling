"""
evaluate.py

STEP 4 of the pipeline (and also used by train.py for validation accuracy).

What it does
------------
Runs a model on the validation or test split, compares each predicted action
with the correct action, and saves:

    results/<run_name>/<split>_predictions.jsonl   one line per test item
    results/<run_name>/<split>_summary.json        accuracy, 95% CI, breakdowns

The metric is step-level action accuracy (action type + target), defined in
actions.is_action_correct(). The error bar is a bootstrap over test items.

How to run
----------
    # zero-shot (N = 0) evaluation of a base model:
    python evaluate.py --model qwen3vl-2b

    # a fine-tuned run (loads the best LoRA adapter saved by train.py):
    python evaluate.py --model qwen3vl-2b --run_name qwen3vl-2b_N100_seed0_random_nested_dataseed1234

    # quick smoke test on 20 items:
    python evaluate.py --model smolvlm-256m --limit 20
"""

import argparse
import os
import time

import actions
import config
import data_utils
import model_utils
import stats


def parse_arguments():
    parser = argparse.ArgumentParser(description="Evaluate a model on AndroidControl steps.")
    parser.add_argument("--model", type=str, required=True, help="A nickname from config.MODEL_IDS.")
    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Name of a training run. If given, the best LoRA adapter of that run is loaded. "
        "If not given, the base model is evaluated zero-shot.",
    )
    parser.add_argument("--split", type=str, default="test", choices=["test", "validation"])
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N items (for quick tests).")
    parser.add_argument("--batch_size", type=int, default=config.EVAL_BATCH_SIZE)
    return parser.parse_args()


def predict_and_score(model, processor, examples, batch_size):
    """
    Generate an answer for every example and score it.

    Returns a list of prediction dicts (one per example) with the raw model
    output, the parsed action, the true action, and whether it was correct.
    This function is also used by train.py to measure validation accuracy.
    """
    predictions = []
    number_of_batches = (len(examples) + batch_size - 1) // batch_size
    start_time = time.time()

    for batch_number in range(number_of_batches):
        batch_examples = examples[batch_number * batch_size : (batch_number + 1) * batch_size]
        batch_images = [data_utils.load_screenshot(example) for example in batch_examples]

        answers = model_utils.generate_answers(model, processor, batch_examples, batch_images)

        for example, answer in zip(batch_examples, answers):
            predicted_action = actions.parse_model_output(answer)
            is_correct = actions.is_action_correct(predicted_action, example["action"])
            predictions.append(
                {
                    "example_id": example["example_id"],
                    "episode_id": example["episode_id"],
                    "test_subsplits": example.get("test_subsplits", []),
                    "model_output": answer,
                    "predicted_action": predicted_action,
                    "true_action": example["action"],
                    "parsed_ok": predicted_action is not None,
                    "correct": bool(is_correct),
                }
            )

        if (batch_number + 1) % 10 == 0 or batch_number + 1 == number_of_batches:
            elapsed_minutes = (time.time() - start_time) / 60.0
            accuracy_so_far = sum(p["correct"] for p in predictions) / len(predictions)
            print(
                "  evaluated " + str(len(predictions)) + "/" + str(len(examples))
                + " items, accuracy so far " + format(accuracy_so_far, ".3f")
                + ", " + format(elapsed_minutes, ".1f") + " min"
            )

    return predictions


def summarize_predictions(predictions):
    """
    Turn the per-item predictions into a summary dict:
      - overall accuracy with a bootstrap 95% CI
      - how often the output could not be parsed
      - accuracy per action type
      - accuracy per official test sub-split (IDD = in-domain, and the
        three out-of-domain ones), when available
    """
    correct_list = [p["correct"] for p in predictions]
    overall = stats.bootstrap_accuracy_ci(correct_list)

    summary = {
        "number_of_items": len(predictions),
        "accuracy": overall["accuracy"],
        "ci_low": overall["ci_low"],
        "ci_high": overall["ci_high"],
        "parse_failure_rate": 1.0 - sum(p["parsed_ok"] for p in predictions) / max(1, len(predictions)),
    }

    # Accuracy per true action type.
    per_action_type = {}
    for action_type in actions.ALL_ACTION_TYPES:
        items = [p for p in predictions if p["true_action"]["action_type"] == action_type]
        if len(items) > 0:
            per_action_type[action_type] = {
                "number_of_items": len(items),
                "accuracy": sum(p["correct"] for p in items) / len(items),
            }
    summary["accuracy_per_action_type"] = per_action_type

    # Accuracy per test sub-split (each item can be in several sub-splits).
    subsplit_names = set()
    for p in predictions:
        for name in p["test_subsplits"]:
            subsplit_names.add(name)
    per_subsplit = {}
    for name in sorted(subsplit_names):
        items = [p for p in predictions if name in p["test_subsplits"]]
        result = stats.bootstrap_accuracy_ci([p["correct"] for p in items])
        result["number_of_items"] = len(items)
        per_subsplit[name] = result
    summary["accuracy_per_test_subsplit"] = per_subsplit

    return summary


def run_evaluation(model_nickname, run_name, split, limit, batch_size):
    """
    Load the model (base or base + adapter), evaluate, and save the results.
    Returns the summary dict.
    """
    # Decide which adapter (if any) to load and where to save results.
    if run_name is None:
        adapter_folder = None
        results_run_name = data_utils.make_zero_shot_run_name(model_nickname)
    else:
        adapter_folder = os.path.join(data_utils.checkpoint_folder(run_name), "best_adapter")
        if not os.path.isdir(adapter_folder):
            raise FileNotFoundError("No trained adapter found at " + adapter_folder + ". Did train.py finish?")
        results_run_name = run_name

    examples = data_utils.read_jsonl(data_utils.split_file_path(split))
    if limit is not None:
        examples = examples[:limit]
    print("Evaluating", model_nickname, "on", len(examples), split, "items.")

    model, processor = model_utils.load_model_for_evaluation(model_nickname, adapter_folder)
    predictions = predict_and_score(model, processor, examples, batch_size)
    summary = summarize_predictions(predictions)

    # Record what was evaluated, so the summary file stands on its own.
    summary["model"] = model_nickname
    summary["run_name"] = results_run_name
    summary["split"] = split
    summary["instruction_level"] = config.INSTRUCTION_LEVEL
    summary["click_distance_threshold"] = config.CLICK_DISTANCE_THRESHOLD
    summary["limit"] = limit

    output_folder = data_utils.results_folder(results_run_name)
    suffix = "" if limit is None else "_limit" + str(limit)
    data_utils.write_jsonl(predictions, os.path.join(output_folder, split + suffix + "_predictions.jsonl"))
    data_utils.write_json(summary, os.path.join(output_folder, split + suffix + "_summary.json"))

    print()
    print("Accuracy: " + format(summary["accuracy"], ".4f")
          + "  (95% CI " + format(summary["ci_low"], ".4f") + " to " + format(summary["ci_high"], ".4f") + ")")
    print("Parse failures: " + format(summary["parse_failure_rate"], ".3f"))
    print("Saved to", output_folder)
    return summary


def main():
    args = parse_arguments()
    run_evaluation(args.model, args.run_name, args.split, args.limit, args.batch_size)


if __name__ == "__main__":
    main()
