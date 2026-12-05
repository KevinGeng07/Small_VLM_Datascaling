"""
data.py: everything about the data.

  - small file helpers (read/write .jsonl and .json, run names)
  - loading a screenshot (and optional mild augmentation)
  - prepare(): AndroidControl TFRecords -> step-level .jsonl files + screenshots
  - subsets(): nested random training subsets for N = 100 ... 10k

One example = one AndroidControl step: (screenshot, instruction, correct action).
"""

import json
import os
import random

from PIL import Image

import config
from actions import normalize_action


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(data, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def run_name(model, n, seed, lr=config.LEARNING_RATE):
    """Folder name for one run, e.g. 'qwen3vl-2b_N100_seed0'. n = 0 means zero-shot.
    A non-default learning rate (used when tuning at N = 1k) is added to the name: '..._lr0.0002'."""
    if n == 0:
        return model + "_N0_zeroshot"
    name = model + "_N" + str(n) + "_seed" + str(seed)
    if lr != config.LEARNING_RATE:
        name += "_lr" + str(lr)
    return name


def subset_path(n):
    return os.path.join(config.DATA_DIR, "subsets_dataseed" + str(config.DATA_SEED), "train_N" + str(n) + ".jsonl")


def load_screenshot(example):
    """Open a step's screenshot and shrink it. Labels use 0-1000 coordinates, so resizing is safe."""
    image = Image.open(os.path.join(config.DATA_DIR, example["image_path"])).convert("RGB")
    scale = config.MAX_IMAGE_SIDE / max(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.BICUBIC)
    return image


def augment(image, rng):
    """Mild photometric augmentation (nothing moves, so click labels stay correct). Off by default."""
    from PIL import ImageEnhance, ImageFilter
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.8, 1.2))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.8, 1.2))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.8, 1.2))
    if rng.random() < 0.2:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.0)))
    return image


# 1. prepare: AndroidControl TFRecords -> step-level jsonl files
# =============================================================================

def prepare():
    """
    Reads the 20 AndroidControl TFRecord files once (each record = one episode) and writes
    data/train_pool.jsonl, data/validation.jsonl, data/test.jsonl and data/images/*.png.
    The official episode splits (splits.json) are respected, so no episode crosses train/test.
    """
    import tensorflow as tf   # only this step needs TensorFlow (to read TFRecords)

    with tf.io.gfile.GFile(os.path.join(config.RAW_DATA_DIR, "splits.json")) as f:
        splits = json.load(f)
    with tf.io.gfile.GFile(os.path.join(config.RAW_DATA_DIR, "test_subsplits.json")) as f:
        test_subsplits = json.load(f)   # IDD (in-domain), app_unseen, task_unseen, category_unseen

    rng = random.Random(0)
    train_ids = list(splits["train"])
    rng.shuffle(train_ids)
    train_ids = set(train_ids[:config.TRAIN_POOL_EPISODES])
    val_ids = list(splits["validation"])
    rng.shuffle(val_ids)
    test_ids = set(splits["test"])

    os.makedirs(os.path.join(config.DATA_DIR, "images"), exist_ok=True)
    steps_by_episode = {}   # episode id -> list of step dicts

    files = sorted(tf.io.gfile.glob(os.path.join(config.RAW_DATA_DIR, "android_control-*-of-00020")))
    for count, record in enumerate(tf.data.TFRecordDataset(files, compression_type="GZIP")):
        if count % 1000 == 0:
            print("read", count, "episodes")
        episode = tf.train.Example()
        episode.ParseFromString(record.numpy())
        feature = episode.features.feature
        episode_id = feature["episode_id"].int64_list.value[0]
        if episode_id not in train_ids and episode_id not in test_ids and episode_id not in val_ids:
            continue

        split = "train" if episode_id in train_ids else ("test" if episode_id in test_ids else "validation")
        goal = feature["goal"].bytes_list.value[0].decode()
        steps = []
        # There is one more screenshot than actions; step i = screenshot i + action i.
        for i, action_bytes in enumerate(feature["actions"].bytes_list.value):
            width = feature["screenshot_widths"].int64_list.value[i]
            height = feature["screenshot_heights"].int64_list.value[i]
            image_path = os.path.join("images", str(episode_id) + "_" + str(i) + ".png")
            with open(os.path.join(config.DATA_DIR, image_path), "wb") as f:
                f.write(feature["screenshots"].bytes_list.value[i])
            action = normalize_action(json.loads(action_bytes.decode()), width, height)
            steps.append({
                "example_id": str(episode_id) + "_" + str(i),
                "episode_id": episode_id,
                "split": split,
                "test_subsplits": [name for name, ids in test_subsplits.items() if episode_id in ids],
                "image_path": image_path,
                "goal": goal,
                "step_instruction": feature["step_instructions"].bytes_list.value[i].decode(),
                "action": action,
                "target_text": json.dumps(action, ensure_ascii=False),
            })
        steps_by_episode[episode_id] = steps

    train_pool = [s for e in sorted(train_ids) if e in steps_by_episode for s in steps_by_episode[e]]
    validation = []
    for episode_id in val_ids:   # whole episodes until ~config.NUM_VALIDATION_STEPS
        if len(validation) >= config.NUM_VALIDATION_STEPS:
            break
        validation += steps_by_episode.get(episode_id, [])
    test = [s for e in sorted(test_ids) if e in steps_by_episode for s in steps_by_episode[e]]

    write_jsonl(train_pool, os.path.join(config.DATA_DIR, "train_pool.jsonl"))
    write_jsonl(validation, os.path.join(config.DATA_DIR, "validation.jsonl"))
    write_jsonl(test, os.path.join(config.DATA_DIR, "test.jsonl"))
    print("train pool", len(train_pool), "| validation", len(validation), "| test", len(test), "steps")



def make_nested_subsets(pool, budgets, seed):
    """
    Shuffle EPISODES (not steps) with the data seed, lay their steps out in that order once,
    and take the first N steps for every N. Every smaller subset is the start of every larger
    one (nested), so curves are monotone in data rather than in sampling luck.
    To try other subset rules later (app-diverse, action-balanced...), write another function
    with the same inputs/outputs and call it in subsets() instead.
    """
    episodes = {}
    for step in pool:
        episodes.setdefault(step["episode_id"], []).append(step)
    order = sorted(episodes)
    random.Random(seed).shuffle(order)
    all_steps = [step for episode_id in order for step in episodes[episode_id]]
    assert max(budgets) <= len(all_steps), "pool too small: raise config.TRAIN_POOL_EPISODES"
    return {n: all_steps[:n] for n in budgets}


def subsets():
    pool = read_jsonl(os.path.join(config.DATA_DIR, "train_pool.jsonl"))
    for n, steps in make_nested_subsets(pool, config.BUDGETS, config.DATA_SEED).items():
        write_jsonl(steps, subset_path(n))
        print("N =", n, "->", subset_path(n))
