"""
prepare_data.py

STEP 1 of the pipeline. Run this once.

What it does
------------
AndroidControl is stored as 20 big TFRecord files (about 46 GB in total).
Each record in those files is one EPISODE (one task done by a human, made of
several steps). For each episode we get:
    - goal               : the high-level task, e.g. "Open Zoho Meet and view the meetings"
    - step_instructions  : one low-level instruction per step
    - actions            : one action per step (a JSON string)
    - screenshots        : one PNG per step, plus one final screenshot
    - screenshot_widths / screenshot_heights

This script reads every episode once and turns the episodes we need into
STEP-LEVEL examples (one example = one step = screenshot + instruction +
correct action). It writes:

    data/images/<episode_id>_<step_index>.png   the screenshot for each step
    data/train_pool.jsonl                        training steps (pool of episodes)
    data/validation.jsonl                        ~500 validation steps
    data/test.jsonl                              all test steps (or a capped number)

Each line of a .jsonl file is one example, written as a JSON dictionary.

Which episodes go where
-----------------------
AndroidControl ships an official split file (splits.json) that assigns every
episode to "train", "validation" or "test". We always respect it, so no episode
is ever split between training and test.
    - train      : we shuffle the training episodes (config.POOL_SELECTION_SEED)
                   and keep the first config.TRAIN_POOL_EPISODES of them as our pool.
                   make_subsets.py later draws N = 100 ... 10k steps from this pool.
    - validation : we take whole episodes until we have about
                   config.NUM_VALIDATION_STEPS steps. Used for early stopping
                   and model selection.
    - test       : the whole official test split (or config.MAX_TEST_EPISODES).
                   Each test example also records which official test sub-splits
                   it belongs to (IDD = in-domain, app_unseen, task_unseen,
                   category_unseen), so we can report in- and out-of-domain scores.

How to run
----------
    # (recommended) download the data once:
    gsutil -m cp -r gs://gresearch/android_control ./raw_data/

    python prepare_data.py
    # or, to read straight from Google Cloud Storage:
    python prepare_data.py --raw_data_dir gs://gresearch/android_control

This script needs TensorFlow only to READ the TFRecord files
(pip install tensorflow-cpu). Nothing else in the repo uses TensorFlow.
"""

import argparse
import json
import os
import random

import tensorflow as tf

import actions
import config


def parse_arguments():
    parser = argparse.ArgumentParser(description="Convert AndroidControl episodes into step-level examples.")
    parser.add_argument(
        "--raw_data_dir",
        type=str,
        default=config.RAW_DATA_DIR,
        help="Folder (or gs:// path) that holds the android_control-*-of-00020 files and splits.json.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=config.PROCESSED_DATA_DIR,
        help="Where to write the processed data.",
    )
    return parser.parse_args()


def read_json_file(path):
    """Read a JSON file. tf.io.gfile works for local paths AND gs:// paths."""
    with tf.io.gfile.GFile(path, "r") as f:
        return json.load(f)


def write_jsonl(examples, path):
    """Write a list of dicts to a .jsonl file (one JSON object per line)."""
    with open(path, "w") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
    print("Wrote", len(examples), "examples to", path)


def choose_episode_ids(splits, test_subsplits):
    """
    Decide which episode ids we keep from each official split.

    Returns three things:
      train_rank      : dict {episode_id: position in the shuffled training order}
      validation_ids  : list of validation episode ids, in a fixed shuffled order
      test_ids        : set of test episode ids we keep
    """
    # The split file stores episode ids as integers.
    train_ids = list(splits["train"])
    validation_ids = list(splits["validation"])
    test_ids = list(splits["test"])

    # Shuffle with a fixed seed so the result is the same every time.
    # We use a separate random.Random object so we never touch the global
    # random state.
    rng = random.Random(config.POOL_SELECTION_SEED)
    rng.shuffle(train_ids)
    rng.shuffle(validation_ids)
    rng.shuffle(test_ids)

    # Keep only the first TRAIN_POOL_EPISODES training episodes.
    train_ids = train_ids[: config.TRAIN_POOL_EPISODES]
    train_rank = {}
    for position, episode_id in enumerate(train_ids):
        train_rank[episode_id] = position

    # Optionally cap the number of test episodes.
    if config.MAX_TEST_EPISODES is not None:
        test_ids = test_ids[: config.MAX_TEST_EPISODES]

    print("Training pool episodes:", len(train_rank))
    print("Validation episodes available:", len(validation_ids))
    print("Test episodes:", len(test_ids))

    return train_rank, validation_ids, set(test_ids)


def get_bytes_list(example_proto, key):
    """Read a list of byte strings from a tf.train.Example feature."""
    return list(example_proto.features.feature[key].bytes_list.value)


def get_int_list(example_proto, key):
    """Read a list of integers from a tf.train.Example feature."""
    return list(example_proto.features.feature[key].int64_list.value)


def episode_to_step_examples(example_proto, split_name, test_subsplit_names, images_dir):
    """
    Turn one episode (a tf.train.Example) into a list of step-level example dicts,
    and save each step's screenshot as a PNG file.
    """
    episode_id = get_int_list(example_proto, "episode_id")[0]
    goal = get_bytes_list(example_proto, "goal")[0].decode("utf-8")
    step_instructions = [s.decode("utf-8") for s in get_bytes_list(example_proto, "step_instructions")]
    action_strings = [a.decode("utf-8") for a in get_bytes_list(example_proto, "actions")]
    screenshots = get_bytes_list(example_proto, "screenshots")
    widths = get_int_list(example_proto, "screenshot_widths")
    heights = get_int_list(example_proto, "screenshot_heights")

    # There is one more screenshot than there are actions (the final screen).
    # Step i uses screenshot i and action i.
    number_of_steps = len(action_strings)

    step_examples = []
    for step_index in range(number_of_steps):
        raw_action = json.loads(action_strings[step_index])
        width = widths[step_index]
        height = heights[step_index]

        normalized_action = actions.raw_action_to_normalized_action(raw_action, width, height)
        target_text = actions.normalized_action_to_text(normalized_action)

        # Save the screenshot exactly as it is stored (PNG bytes), no re-encoding.
        image_filename = str(episode_id) + "_" + str(step_index) + ".png"
        image_path = os.path.join(images_dir, image_filename)
        if not os.path.exists(image_path):
            with open(image_path, "wb") as f:
                f.write(screenshots[step_index])

        step_example = {
            "example_id": str(episode_id) + "_" + str(step_index),
            "episode_id": episode_id,
            "step_index": step_index,
            "split": split_name,
            "test_subsplits": test_subsplit_names,
            # We store the image path relative to the data folder, so you can
            # move the whole data folder without breaking anything.
            "image_path": os.path.join("images", image_filename),
            "screen_width": width,
            "screen_height": height,
            "goal": goal,
            "step_instruction": step_instructions[step_index],
            "raw_action": raw_action,
            "action": normalized_action,
            "target_text": target_text,
        }
        step_examples.append(step_example)

    return step_examples


def main():
    args = parse_arguments()

    images_dir = os.path.join(args.output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    # ---- Read the official split files ------------------------------------
    splits = read_json_file(os.path.join(args.raw_data_dir, "splits.json"))
    test_subsplits = read_json_file(os.path.join(args.raw_data_dir, "test_subsplits.json"))

    train_rank, validation_ids_in_order, test_ids = choose_episode_ids(splits, test_subsplits)
    validation_id_set = set(validation_ids_in_order)

    # For each test episode, which sub-splits does it belong to?
    # (An episode can belong to more than one, e.g. app_unseen AND category_unseen.)
    subsplits_of_episode = {}
    for subsplit_name, episode_id_list in test_subsplits.items():
        for episode_id in episode_id_list:
            if episode_id not in subsplits_of_episode:
                subsplits_of_episode[episode_id] = []
            subsplits_of_episode[episode_id].append(subsplit_name)

    # ---- Read every TFRecord file once -----------------------------------
    file_pattern = os.path.join(args.raw_data_dir, "android_control-*-of-00020")
    record_files = sorted(tf.io.gfile.glob(file_pattern))
    if len(record_files) == 0:
        raise FileNotFoundError("No files matched " + file_pattern)
    print("Found", len(record_files), "TFRecord files.")

    # We collect examples per episode first, so we can order them afterwards.
    train_examples_by_episode = {}
    validation_examples_by_episode = {}
    test_examples = []

    # The files are GZIP-compressed TFRecords.
    dataset = tf.data.TFRecordDataset(record_files, compression_type="GZIP")

    number_of_episodes_seen = 0
    for raw_record in dataset:
        number_of_episodes_seen = number_of_episodes_seen + 1
        if number_of_episodes_seen % 500 == 0:
            print("  read", number_of_episodes_seen, "episodes so far...")

        example_proto = tf.train.Example()
        example_proto.ParseFromString(raw_record.numpy())
        episode_id = get_int_list(example_proto, "episode_id")[0]

        if episode_id in train_rank:
            step_examples = episode_to_step_examples(example_proto, "train", [], images_dir)
            train_examples_by_episode[episode_id] = step_examples
        elif episode_id in validation_id_set:
            step_examples = episode_to_step_examples(example_proto, "validation", [], images_dir)
            validation_examples_by_episode[episode_id] = step_examples
        elif episode_id in test_ids:
            names = subsplits_of_episode.get(episode_id, [])
            step_examples = episode_to_step_examples(example_proto, "test", names, images_dir)
            test_examples.extend(step_examples)
        else:
            # An episode we do not need (a training episode outside our pool).
            continue

    print("Finished reading", number_of_episodes_seen, "episodes.")

    # ---- Training pool: keep the shuffled episode order -------------------
    # make_subsets.py relies on this order being fixed, but it re-shuffles
    # with config.DATA_SEED, so this order is only a starting point.
    train_episode_ids_in_order = sorted(train_examples_by_episode.keys(), key=lambda e: train_rank[e])
    train_pool = []
    for episode_id in train_episode_ids_in_order:
        train_pool.extend(train_examples_by_episode[episode_id])

    largest_budget = max(config.DATA_BUDGETS)
    if len(train_pool) < largest_budget:
        raise RuntimeError(
            "The training pool has only " + str(len(train_pool)) + " steps, but the largest "
            "budget is " + str(largest_budget) + ". Increase config.TRAIN_POOL_EPISODES and re-run."
        )

    # ---- Validation: whole episodes until we reach about N steps -----------
    validation_examples = []
    for episode_id in validation_ids_in_order:
        if episode_id not in validation_examples_by_episode:
            continue
        if len(validation_examples) >= config.NUM_VALIDATION_STEPS:
            break
        validation_examples.extend(validation_examples_by_episode[episode_id])

    # ---- Write everything --------------------------------------------------
    write_jsonl(train_pool, os.path.join(args.output_dir, "train_pool.jsonl"))
    write_jsonl(validation_examples, os.path.join(args.output_dir, "validation.jsonl"))
    write_jsonl(test_examples, os.path.join(args.output_dir, "test.jsonl"))

    # A small summary, handy to check that nothing went wrong.
    print()
    print("Summary")
    print("  training pool steps :", len(train_pool), "from", len(train_examples_by_episode), "episodes")
    print("  validation steps    :", len(validation_examples))
    print("  test steps          :", len(test_examples))
    action_type_counts = {}
    for example in test_examples:
        action_type = example["action"]["action_type"]
        action_type_counts[action_type] = action_type_counts.get(action_type, 0) + 1
    print("  test action types   :", action_type_counts)


if __name__ == "__main__":
    main()
