# How Much Real Data Do Small VLMs Need? Experiment 1 code

This repo has the code for the first stage of the project: **baseline
fine-tuning with no augmentation** (Experiment 1). It fine-tunes small
vision-language models on AndroidControl with different amounts of real
labeled data and measures how accuracy grows with the amount of data.

- **One example** = one AndroidControl step: (screenshot, instruction, correct action).
- **N** = the number of real labeled training steps: 100, 300, 1k, 3k, 10k (N = 100 is the few-shot setting).
- **Models**: SmolVLM 256M (cheap pipeline check), SmolVLM 2.2B, Qwen3-VL 2B.
- **Target T**: the zero-shot test score of Qwen3-VL 8B.
- **Training**: LoRA (rank 16) on the language model and projector, vision encoder frozen, length matched in epochs.
- **Seeds**: 3 training seeds at N = 100, 1 elsewhere (21 runs). Easy to change in `config.py`.
- **Error bars**: bootstrap over test items.

The code is written to be read and edited. It uses plain PyTorch and Hugging
Face `transformers`/`peft`, simple functions, and many comments. There is no
framework magic: the training loop is written out step by step in `train.py`.

---

## Files

| File | What it does |
|---|---|
| `config.py` | **Every setting in one place** (paths, models, budgets, seeds, LoRA, learning rate, ...). Start here. |
| `prepare_data.py` | Step 1. Reads AndroidControl and writes step-level train / validation / test files. |
| `make_subsets.py` | Step 2. Draws the nested training subsets for N = 100 ... 10k. |
| `train.py` | Step 3. Trains one model on one N with one seed (LoRA, validation, early stopping). |
| `evaluate.py` | Step 4. Scores a model (zero-shot or fine-tuned) on the test or validation split. |
| `zero_shot_target.py` | Computes the target T (Qwen3-VL 8B zero-shot). |
| `run_grid.py` | Step 5. Runs the whole Experiment 1 grid (or part of it) with one command. |
| `summarize_results.py` | Step 6. Table, accuracy-vs-N plot, curve fit and N* with bootstrap CIs. |
| `actions.py` | The prompt, the action format, parsing model output, and scoring. |
| `data_utils.py` | Reading/writing files, loading screenshots, optional augmentation, run names. |
| `model_utils.py` | Loading models, adding LoRA, building training batches, generating answers. |
| `stats.py` | Bootstrap CIs, the log-linear curve fit, solving for N*. |
| `sanity_checks.py` | Quick CPU-only checks of formatting, parsing, scoring, subsets and stats. |

---

## Setup

```bash
# 1. Python environment (3.10+)
python -m venv .venv
source .venv/bin/activate

# 2. PyTorch for your CUDA version (see https://pytorch.org), then:
pip install -r requirements.txt

# 3. Only for prepare_data.py (reads TFRecord files):
pip install -r requirements-data.txt

# 4. Check that the basic pieces work (no GPU needed):
python sanity_checks.py
```

Model weights download automatically from Hugging Face the first time they are
used. Qwen3-VL 8B needs about 18 GB of GPU memory in bfloat16; the others need less.

---

## Step 1: prepare the data

AndroidControl is public on Google Cloud Storage (about 46 GB of TFRecord files).
Download it once (recommended):

```bash
mkdir -p raw_data
gsutil -m cp -r gs://gresearch/android_control ./raw_data/
python prepare_data.py
```

Or read straight from the bucket (slower, but no local copy):

```bash
python prepare_data.py --raw_data_dir gs://gresearch/android_control
```

This writes:

- `data/train_pool.jsonl`: steps from 3,000 randomly chosen training episodes (`config.TRAIN_POOL_EPISODES`)
- `data/validation.jsonl`: about 500 steps from the official validation split (for early stopping and model selection)
- `data/test.jsonl`: the official test split, with the test sub-split of each item (IDD = in-domain; app_unseen, task_unseen, category_unseen = out-of-domain)
- `data/images/*.png`: one screenshot per step

The official episode-level splits are always respected, so no episode is ever split between train and test.

## Step 2: make the nested subsets

```bash
python make_subsets.py
```

This writes `data/subsets/random_nested_dataseed1234/train_N100.jsonl` ... `train_N10000.jsonl`.
Subsets are drawn by whole episodes and are **nested**: the N = 100 set is the
first 100 lines of the N = 300 set, and so on.

Two separate seeds are used on purpose:

- the **data seed** (`config.DATA_SEED`, `--data_seed`) decides *which* examples are in each subset;
- the **training seed** (`train.py --seed`) decides LoRA initialization, dropout and data order.

To try other subset strategies later (app-diverse, action-balanced, narrow...),
add a function to `make_subsets.py` and register it in `SUBSET_STRATEGIES`.

## Step 3: set the target T (before any training)

```bash
python zero_shot_target.py --limit 50   # quick smoke test first
python zero_shot_target.py              # full run -> results/target_T.json
```

Record T in your pre-registration note before looking at fine-tuning results.

## Step 4: pipeline check with SmolVLM 256M

Run the cheapest model end to end first:

```bash
python evaluate.py --model smolvlm-256m --limit 20          # zero-shot smoke test
python train.py --model smolvlm-256m --budget 100 --seed 0  # one tiny run
python evaluate.py --model smolvlm-256m --run_name smolvlm-256m_N100_seed0_random_nested_dataseed1234
```

Things to check: the training loss goes down, `checkpoints/<run>/train_log.jsonl`
has validation rounds, and `results/<run>/test_predictions.jsonl` has sensible
`model_output` values (a high `parse_failure_rate` means the model is not
writing valid JSON).

## Step 5: tune the learning rate once at N = 1k

The proposal tunes hyperparameters once at N = 1k and then freezes them. This
uses the **validation** split only:

```bash
python run_grid.py --tune --models qwen3vl-2b
```

It prints validation accuracy for each learning rate in `TUNING_LEARNING_RATES`
(top of `run_grid.py`). Put the best one into `config.LEARNING_RATE`.

## Step 6: run the Experiment 1 grid

```bash
python run_grid.py --dry_run    # print every command, run nothing
python run_grid.py              # run everything, in order
```

The grid is: target T, zero-shot (N = 0) for each model, then every training
run followed by its test evaluation. The 256M model goes first. Finished jobs
are skipped, so you can stop and restart at any time. Useful variations:

```bash
python run_grid.py --models smolvlm-256m                 # only the pipeline-check model
python run_grid.py --stage train --models qwen3vl-2b     # only training, one model
python run_grid.py --stage test                          # only test evaluations
python run_grid.py --budgets 100 300 --seeds 0 1 2       # override budgets and seeds
```

On a cluster, use `--dry_run` and paste the printed commands into your job scripts.

## Step 7: summarize

```bash
python summarize_results.py
```

This writes into `results/`:

- `experiment1_table.csv`: accuracy and 95% CI for every run, plus seed means
- `experiment1_n_star.csv`: the fitted curve `accuracy = a + b * log10(N)` per model, N* (where the curve reaches T), and its paired-bootstrap 95% CI. `inf` means "never reaches T".
- `experiment1_curves.png`: accuracy vs N (log x-axis) with T as a dashed line

---

## Design choices to check before the main runs

These are reasonable defaults, but each one is a decision you may want to change in `config.py`:

1. **Instruction level** (`INSTRUCTION_LEVEL = "high"`): the model sees only the episode goal. `"low"` also gives the step instruction, which is easier and may avoid a floor for the 256M model.
2. **No action history**: the model sees only the current screenshot and the instruction, not its previous actions.
3. **Screenshot only**: the accessibility tree is not used.
4. **Click scoring** (`CLICK_DISTANCE_THRESHOLD = 0.14`): a click is correct if it is within 14% of the screen (normalized units) of the true click. The AndroidControl paper instead checks whether the click lands in the right UI element, which needs the accessibility tree.
5. **Text matching**: `input_text` and `open_app` need an exact match after lowercasing and trimming spaces.
6. **Model ids** (`MODEL_IDS`): double-check them on Hugging Face, especially which SmolVLM 2.2B release you want.
7. **Seeds** (`SEEDS_PER_BUDGET`): 3 seeds only at N = 100, matching the 21-run table. Add `300: [0, 1, 2]` for 3 seeds at N <= 300.
8. **Early stopping metric** (`VALIDATION_SELECTION_METRIC = "loss"`): validation loss is cheap. `"accuracy"` matches the real metric but costs a generation pass per validation round.
9. **Image size** (`MAX_IMAGE_SIDE = 1024`): smaller is faster, larger may help small text and icons.

## Overfitting and augmentation

Experiment 1 is the **no-augmentation baseline** that Experiment 2 is measured
against, so augmentation is off by default. Overfitting at small N is handled by:
a held-out validation split, early stopping with best-checkpoint saving,
capped epochs (`NUM_EPOCHS = 5`), LoRA dropout (0.05), weight decay (0.01), and
a frozen vision encoder.

If you do want mild augmentation, pass `--augment` to `train.py` (or set
`USE_AUGMENTATION = True`). It only changes brightness, contrast, saturation
and blur, so click coordinates stay correct. If you use it, apply it to every
Experiment 1 run so the curves stay comparable.

---

## What was and was not tested

- `sanity_checks.py` passes (formatting, parsing, scoring, nested subsets, statistics).
- `prepare_data.py`'s episode parsing was run on real AndroidControl records.
- The LoRA layer selection was checked on small randomly initialized Qwen3-VL and SmolVLM (Idefics3) models: it picks the language model and projector layers and leaves the vision encoder frozen.
- The full training and evaluation loop has **not** been run on a GPU yet. Run the Step 4 pipeline check first.
