"""
data_utils.py

Small helper functions used by several scripts:

  - reading and writing .jsonl files
  - loading a screenshot from disk (and shrinking it)
  - optional mild image augmentation (OFF by default)
  - building run names and result folders, so every script agrees on them

None of these functions know anything about models. Model code is in
model_utils.py.
"""

import json
import os
import random

from PIL import Image, ImageEnhance, ImageFilter

import config


# -----------------------------------------------------------------------------
# .jsonl files
# -----------------------------------------------------------------------------

def read_jsonl(path):
    """Read a .jsonl file (one JSON object per line) into a list of dicts."""
    examples = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def write_jsonl(examples, path):
    """Write a list of dicts to a .jsonl file (one JSON object per line)."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")


def write_json(data, path):
    """Write one dict to a nicely indented .json file."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def read_json(path):
    with open(path, "r") as f:
        return json.load(f)


# -----------------------------------------------------------------------------
# Screenshots
# -----------------------------------------------------------------------------

def load_screenshot(example):
    """
    Open the screenshot for one example and shrink it so its longest side is at
    most config.MAX_IMAGE_SIDE pixels. Returns a PIL image in RGB mode.

    Shrinking does not change the label, because action coordinates are on a
    0-1000 scale relative to the screen size.
    """
    full_path = os.path.join(config.PROCESSED_DATA_DIR, example["image_path"])
    image = Image.open(full_path).convert("RGB")

    width, height = image.size
    longest_side = max(width, height)
    if longest_side > config.MAX_IMAGE_SIDE:
        scale = config.MAX_IMAGE_SIDE / longest_side
        new_width = int(round(width * scale))
        new_height = int(round(height * scale))
        image = image.resize((new_width, new_height), Image.BICUBIC)

    return image


def augment_screenshot(image, rng):
    """
    Mild PHOTOMETRIC augmentation: random brightness, contrast, saturation and
    an occasional slight blur. Nothing moves on the screen, so the click
    coordinates in the label stay correct.

    `rng` is a random.Random object, so augmentation is reproducible per seed.

    This is only used when config.USE_AUGMENTATION is True (it is False by
    default, because Experiment 1 is the no-augmentation baseline).
    """
    # Each factor is drawn from [1 - amount, 1 + amount]. A factor of 1.0
    # means "no change".
    brightness_factor = rng.uniform(1.0 - config.AUGMENT_BRIGHTNESS, 1.0 + config.AUGMENT_BRIGHTNESS)
    contrast_factor = rng.uniform(1.0 - config.AUGMENT_CONTRAST, 1.0 + config.AUGMENT_CONTRAST)
    saturation_factor = rng.uniform(1.0 - config.AUGMENT_SATURATION, 1.0 + config.AUGMENT_SATURATION)

    image = ImageEnhance.Brightness(image).enhance(brightness_factor)
    image = ImageEnhance.Contrast(image).enhance(contrast_factor)
    image = ImageEnhance.Color(image).enhance(saturation_factor)

    if rng.random() < config.AUGMENT_BLUR_PROBABILITY:
        blur_radius = rng.uniform(0.3, 1.0)
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    return image


# -----------------------------------------------------------------------------
# Run names and folders
# -----------------------------------------------------------------------------

def make_run_name(model_nickname, budget, train_seed, strategy=None, data_seed=None):
    """
    A readable, unique name for one training run, used for folder names.
    Example: "qwen3vl-2b_N100_seed0_random_nested_dataseed1234"
    """
    if strategy is None:
        strategy = config.SUBSET_STRATEGY
    if data_seed is None:
        data_seed = config.DATA_SEED
    return (
        model_nickname
        + "_N" + str(budget)
        + "_seed" + str(train_seed)
        + "_" + strategy
        + "_dataseed" + str(data_seed)
    )


def make_zero_shot_run_name(model_nickname):
    """The name used for a model evaluated with no fine-tuning (N = 0)."""
    return model_nickname + "_N0_zeroshot"


def checkpoint_folder(run_name):
    """Where train.py saves the LoRA adapter and logs for one run."""
    return os.path.join(config.CHECKPOINTS_DIR, run_name)


def results_folder(run_name):
    """Where evaluate.py saves predictions and scores for one run."""
    return os.path.join(config.RESULTS_DIR, run_name)


def split_file_path(split_name):
    """Path to data/validation.jsonl or data/test.jsonl."""
    return os.path.join(config.PROCESSED_DATA_DIR, split_name + ".jsonl")


def make_random_generator(seed):
    """A private random number generator (does not touch Python's global one)."""
    return random.Random(seed)
