"""
config.py: every setting for Experiment 1, in one place.

Other files read these with `import config` and `config.NAME`.
This is normally the only file you need to edit.
"""

RAW_DATA_DIR = "raw_data/android_control"   # or "gs://gresearch/android_control"
DATA_DIR = "data"                           # processed steps + screenshots
CHECKPOINT_DIR = "checkpoints"              # one LoRA adapter folder per run
RESULTS_DIR = "results"                     # predictions + scores per run

# Short nickname -> Hugging Face model id. Check the ids before your first run.
MODELS = {
    "smolvlm-256m": "HuggingFaceTB/SmolVLM-256M-Instruct",
    "smolvlm-2.2b": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    "qwen3vl-2b": "Qwen/Qwen3-VL-2B-Instruct",
    "qwen3vl-8b": "Qwen/Qwen3-VL-8B-Instruct",   # only used zero-shot, for T
}
TRAINED_MODELS = ["smolvlm-256m", "smolvlm-2.2b", "qwen3vl-2b"]  # 256M first = cheap pipeline check
TARGET_MODEL = "qwen3vl-8b"

# Data budgets and seeds (the proposal's table: 3 seeds at N = 100, 1 elsewhere = 21 runs).
BUDGETS = [100, 300, 1000, 3000, 10000]
SEEDS = {100: [0, 1, 2]}          # any N not listed here gets seed 0 only
DATA_SEED = 1234                  # decides WHICH steps are in each subset (separate from the training seed)
TRAIN_POOL_EPISODES = 3000        # training episodes kept by `prepare` (~18k steps, enough for N = 10k)
NUM_VALIDATION_STEPS = 500        # from the official validation split; used for early stopping only

# What the model sees.
INSTRUCTION_LEVEL = "high"        # "high" = goal only, "low" = goal + step instruction
MAX_IMAGE_SIDE = 1024             # screenshots (1080x2400) are shrunk to this longest side

# LoRA on the language model + projector; the vision encoder stays frozen.
LORA_RANK = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_KEYWORDS = ["text_model", "language_model",   # language model (SmolVLM, Qwen3-VL)
                 "connector", "merger"]            # projector      (SmolVLM, Qwen3-VL)

# Training (tune the learning rate once at N = 1k on validation, then freeze it).
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 2              # effective batch = 8
NUM_EPOCHS = 5                    # length matched in epochs; early stopping may end sooner
WARMUP_FRACTION = 0.03
PATIENCE = 2                      # stop after this many epochs without a better validation loss
USE_AUGMENTATION = False          # Exp. 1 is the no-augmentation baseline; True = mild color/blur only

# Evaluation.
EVAL_BATCH_SIZE = 16
MAX_NEW_TOKENS = 64
CLICK_THRESHOLD = 0.14            # a click is right if within 14% of the screen of the true click
NUM_BOOTSTRAP = 10000
