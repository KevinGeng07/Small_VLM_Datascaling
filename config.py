"""
config.py

This file holds every setting for Experiment 1 in one place.

Every other script imports this file with `import config` and reads values
like `config.LEARNING_RATE`. If you want to change something (a path, a model,
the learning rate, the list of data budgets...), change it HERE so that every
script sees the same value.

Most scripts also accept command-line flags (for example `--learning_rate`)
that override the value from this file for a single run. The values in this
file are the defaults that are used when you do not pass a flag.

Nothing in this file runs any code. It is just a list of plain Python values.
"""

import os


# -----------------------------------------------------------------------------
# 1. Folders on disk
# -----------------------------------------------------------------------------

# The root folder of this repository (the folder that contains this file).
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))

# Where the raw AndroidControl TFRecord files live.
# You can either point this at the Google Cloud bucket directly
# ("gs://gresearch/android_control") or, much faster for repeated use,
# download the bucket once with:
#     gsutil -m cp -r gs://gresearch/android_control ./raw_data/
# and point this at the local copy.
RAW_DATA_DIR = os.path.join(REPO_ROOT, "raw_data", "android_control")

# Where prepare_data.py writes the processed, step-level data
# (one JSON line per step, plus the screenshot PNG files).
PROCESSED_DATA_DIR = os.path.join(REPO_ROOT, "data")

# Where make_subsets.py writes the training subsets. Each strategy + data seed
# gets its own sub-folder, e.g. data/subsets/random_nested_dataseed1234/train_N100.jsonl
SUBSETS_DIR = os.path.join(PROCESSED_DATA_DIR, "subsets")

# Where train.py saves LoRA adapters (one folder per run).
CHECKPOINTS_DIR = os.path.join(REPO_ROOT, "checkpoints")

# Where evaluate.py saves predictions and scores (one folder per run).
RESULTS_DIR = os.path.join(REPO_ROOT, "results")


# -----------------------------------------------------------------------------
# 2. Models
# -----------------------------------------------------------------------------

# We refer to each model by a short nickname everywhere in the code
# (in folder names, on the command line, in result tables).
# This dictionary maps each nickname to its Hugging Face model id.
#
# NOTE: double-check these ids on huggingface.co before your first run.
#   - "smolvlm-256m": the 256M SmolVLM model (the cheap pipeline check).
#   - "smolvlm-2.2b": the 2.2B SmolVLM model. We use the SmolVLM2 release
#     because it is the 2.2B model described in the SmolVLM paper. If you
#     prefer the original SmolVLM-Instruct (also 2.2B), swap the id here.
#   - "qwen3vl-2b": Qwen3-VL 2B Instruct.
#   - "qwen3vl-8b": Qwen3-VL 8B Instruct. Only used zero-shot, to set target T.
MODEL_IDS = {
    "smolvlm-256m": "HuggingFaceTB/SmolVLM-256M-Instruct",
    "smolvlm-2.2b": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    "qwen3vl-2b": "Qwen/Qwen3-VL-2B-Instruct",
    "qwen3vl-8b": "Qwen/Qwen3-VL-8B-Instruct",
}

# The three models that get fine-tuned in Experiment 1.
# The 256M model is listed first on purpose: run it first as a cheap check
# that the whole pipeline works before spending compute on the bigger models.
EXPERIMENT_1_MODELS = ["smolvlm-256m", "smolvlm-2.2b", "qwen3vl-2b"]

# The model whose zero-shot score defines the target T.
TARGET_MODEL = "qwen3vl-8b"


# -----------------------------------------------------------------------------
# 3. Data
# -----------------------------------------------------------------------------

# The real-data budgets N (number of labeled training STEPS, not episodes).
# One example = one AndroidControl step = (screenshot, instruction, correct action).
# N = 100 is the few-shot setting.
DATA_BUDGETS = [100, 300, 1000, 3000, 10000]

# The DATA seed decides WHICH examples go into each subset.
# It is deliberately separate from the TRAINING seed (which decides LoRA
# initialization and the order examples are shown in). Keep the data seed
# fixed for the main curves so every model sees exactly the same N=100
# examples, the same N=300 examples, and so on.
DATA_SEED = 1234

# How the training subsets are chosen. make_subsets.py has one function per
# strategy; "random_nested" is the one used for the main Experiment 1 curves.
# Other strategies (app-diverse, action-balanced, narrow) can be added later
# for a data-composition experiment; see make_subsets.py for where to add them.
SUBSET_STRATEGY = "random_nested"

# How many training episodes to keep (after shuffling) when preparing data.
# We do not need all 13,603 training episodes, because the biggest budget is
# 10,000 steps and an episode has roughly 5-7 steps. Keeping 3,000 episodes
# gives a comfortable margin and saves a lot of disk space.
# prepare_data.py will stop with a clear error if this is not enough.
TRAIN_POOL_EPISODES = 3000

# Seed used ONCE by prepare_data.py to pick which training episodes go into
# the pool above. This is different from DATA_SEED on purpose: you can change
# DATA_SEED (to draw different subsets) without re-running prepare_data.py.
POOL_SELECTION_SEED = 0

# How many validation steps to use for early stopping and model selection.
# These come from AndroidControl's official "validation" split, so they never
# overlap with the training pool or the test set.
# The test set is used ONLY for final numbers, never for choosing anything.
NUM_VALIDATION_STEPS = 500

# Optional cap on the number of TEST episodes, to make evaluation cheaper.
# None means "use the whole official test split" (about 1,500 episodes).
# If you set a number, the same episodes are used for every model, so results
# stay comparable.
MAX_TEST_EPISODES = None

# Which instruction the model sees.
#   "high" = only the episode goal ("Open Zoho Meet and view scheduled meetings").
#   "low"  = the goal AND the step-level instruction ("Go to the Past section").
# High-level is the harder, more realistic agent setting. Low-level is easier
# and may avoid floor effects for the 256M model. Pick one and keep it fixed.
INSTRUCTION_LEVEL = "high"

# Screenshots are 1080 x 2400 pixels, which is a lot of image tokens.
# We shrink every screenshot so that its longest side is at most this many
# pixels before giving it to the model. Because actions use coordinates
# scaled to 0-1000, shrinking the image does NOT change the labels.
MAX_IMAGE_SIDE = 1024


# -----------------------------------------------------------------------------
# 4. Seeds for Experiment 1
# -----------------------------------------------------------------------------

# Training seeds per budget. Budgets not listed here get a single seed.
# The proposal's run table uses 3 seeds at N = 100 and 1 seed elsewhere
# (21 runs in total). The statistics section mentions 3 seeds for N <= 300;
# to do that, add `300: [0, 1, 2]` below (this adds 6 runs).
SEEDS_PER_BUDGET = {
    100: [0, 1, 2],
}
DEFAULT_SEEDS = [0]


# -----------------------------------------------------------------------------
# 5. LoRA settings
# -----------------------------------------------------------------------------

# LoRA rank and scaling. Rank 16 matches the proposal.
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05

# Which parts of the model get LoRA adapters.
# We put LoRA on every Linear layer whose name contains one of these words.
#   - "text_model"     = the language model inside SmolVLM
#   - "language_model" = the language model inside Qwen3-VL
#   - "connector"      = the vision-to-text projector inside SmolVLM
#   - "merger"         = the vision-to-text projector inside Qwen3-VL
# The vision encoder ("vision_model" in SmolVLM, "visual.blocks" in Qwen3-VL)
# does not match any of these words, so it stays frozen.
LORA_LANGUAGE_MODEL_KEYWORDS = ["text_model", "language_model"]
LORA_PROJECTOR_KEYWORDS = ["connector", "merger"]


# -----------------------------------------------------------------------------
# 6. Training hyperparameters
# -----------------------------------------------------------------------------
# The proposal says: tune these once at N = 1k (on the validation split),
# then freeze them for every run. run_grid.py has a "--tune" mode for that.

LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01

# How many examples go through the model at once, and how many of those
# mini-batches we add up before each optimizer step.
# Effective batch size = PER_DEVICE_BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS.
PER_DEVICE_BATCH_SIZE = 4
GRADIENT_ACCUMULATION_STEPS = 2

# Training length is matched in EPOCHS (not optimizer steps), as in the
# proposal. This is the maximum; early stopping may end a run sooner.
NUM_EPOCHS = 5

# Fraction of the total optimizer steps used for learning-rate warmup.
WARMUP_FRACTION = 0.03

# Clip gradients to this norm to avoid rare huge updates.
MAX_GRAD_NORM = 1.0

# Gradient checkpointing saves a lot of GPU memory at the cost of ~30% speed.
USE_GRADIENT_CHECKPOINTING = True

# How many times per epoch to run validation. 1 means "at the end of each
# epoch". For tiny budgets (N = 100) one evaluation per epoch is plenty.
VALIDATIONS_PER_EPOCH = 1

# Early stopping: stop if the validation score has not improved for this many
# validation rounds in a row. The best adapter is always the one we keep.
EARLY_STOPPING_PATIENCE = 2

# What we early-stop on and select the best checkpoint by:
#   "loss"     = validation loss (cheap: one forward pass per example).
#   "accuracy" = validation action accuracy (slower: needs text generation,
#                but it is the metric we actually care about).
# Validation loss is ALWAYS logged. Accuracy is logged only if selected here.
VALIDATION_SELECTION_METRIC = "loss"


# -----------------------------------------------------------------------------
# 7. Optional image augmentation (OFF by default)
# -----------------------------------------------------------------------------
# Experiment 1 is the no-augmentation baseline that Experiment 2 is measured
# against, so augmentation is OFF by default. If you turn it on, only mild
# PHOTOMETRIC changes are used (brightness, contrast, saturation, blur).
# These do not move anything on screen, so click coordinates stay correct.
USE_AUGMENTATION = False
AUGMENT_BRIGHTNESS = 0.2   # +-20% brightness
AUGMENT_CONTRAST = 0.2     # +-20% contrast
AUGMENT_SATURATION = 0.2   # +-20% saturation
AUGMENT_BLUR_PROBABILITY = 0.2  # 20% of images get a slight Gaussian blur


# -----------------------------------------------------------------------------
# 8. Evaluation settings
# -----------------------------------------------------------------------------

# Batch size for generation during evaluation.
EVAL_BATCH_SIZE = 16

# The longest answer we let the model write. A JSON action is ~20-40 tokens.
MAX_NEW_TOKENS = 64

# A predicted click counts as correct if it is within this distance of the true
# click, measured in normalized screen units (0 to 1 on each axis).
# 0.14 is the threshold used by Android-in-the-Wild style evaluations.
CLICK_DISTANCE_THRESHOLD = 0.14

# Number of bootstrap resamples of test items used for error bars.
NUM_BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 0
