# Experiment 1: how much real data does each small VLM need?

Plain PyTorch, Hugging Face `transformers` and `peft`. You run every step through `main.py`, and normally only edit `config.py`.

| File | What it holds |
|---|---|
| `config.py` | Every setting: paths, models, budgets, seeds, LoRA, learning rate, evaluation |
| `main.py` | Command line for every step, plus `grid` (runs all jobs in order) |
| `data.py` | `prepare` (AndroidControl -> step files), `subsets` (nested N), screenshots, file helpers |
| `actions.py` | Prompt, action format, parsing model output, scoring |
| `model.py` | Loading models, training batches (loss on answer only), generation |
| `train.py` | The LoRA training loop with validation and early stopping |
| `evaluate.py` | Test/validation scoring with bootstrap CIs |
| `summarize.py` | Results table, plot, N* per model |

- **Data:** AndroidControl. One example is one step (screenshot, instruction, correct action).
- **Budgets:** N = 100, 300, 1k, 3k, 10k real steps, as nested subsets drawn by whole episodes.
- **Models:** SmolVLM 256M (pipeline check), SmolVLM 2.2B, Qwen3-VL 2B. LoRA rank 16 on the language model and projector; the vision encoder is frozen. No augmentation.
- **Target T:** Qwen3-VL 8B zero-shot test accuracy.
- **Seeds:** 3 at N = 100, 1 elsewhere (21 training runs).
- **Error bars:** bootstrap over test items.

## Setup

```bash
pip install -r requirements.txt
mkdir -p raw_data && gsutil -m cp -r gs://gresearch/android_control ./raw_data/   # ~46 GB
```

## Steps

```bash
python main.py prepare      # data/train_pool.jsonl, validation.jsonl, test.jsonl, images/
python main.py subsets      # data/subsets_dataseed1234/train_N100.jsonl ... train_N10000.jsonl
python main.py target       # T: Qwen3-VL 8B zero-shot -> results/qwen3vl-8b_N0_zeroshot/

# pipeline check with the smallest model
python main.py eval  --model smolvlm-256m --limit 20          # zero-shot smoke test
python main.py train --model smolvlm-256m --n 100 --seed 0
python main.py eval  --model smolvlm-256m --n 100 --seed 0

# tune the learning rate once at N = 1k, on VALIDATION, then set LEARNING_RATE
for lr in 5e-5 1e-4 2e-4 5e-4; do
  python main.py train --model qwen3vl-2b --n 1000 --lr $lr
  python main.py eval  --model qwen3vl-2b --n 1000 --lr $lr --split validation
done

python main.py grid --dry_run   # list all 46 jobs (target, zero-shot points, 21 train + eval)
python main.py grid             # run them; finished jobs are skipped on restart
python main.py summarize        # results/experiment1.csv (accuracy, N* with CI) + experiment1.png
```

## What each step does

- **prepare:** reads each episode once and keeps the official train/validation/test split. It keeps 3,000 shuffled training episodes as the pool and about 500 validation steps. Test steps record their sub-split (IDD = in-domain; app/task/category_unseen = out-of-domain).
- **subsets:** shuffles episodes with `DATA_SEED` and takes the first N steps, so each smaller set is the start of the larger one. The data seed (which examples) is separate from the training seed (LoRA init and order).
- **train:** a plain PyTorch loop. Loss is on the answer tokens only. It checks validation loss after each epoch, saves the best adapter, and stops after 2 epochs without improvement. Training length is matched in epochs (up to 5). The test set is never used here.
- **eval:** greedy decoding, then parses the JSON action and scores step accuracy (action type plus target). It writes predictions and a summary with a 95% bootstrap CI and in- and out-of-domain accuracy.
- **summarize:** fits `accuracy = a + b * log10(N)` per model on seed-averaged points and solves for N* where the curve reaches T. The CI comes from a paired bootstrap over test items. `inf` means the model never reaches T.

## Defaults to check before the main runs

- `INSTRUCTION_LEVEL = "high"`: the model sees only the goal. `"low"` adds the step instruction, which is easier.
- No action history and no accessibility tree; the model gets the screenshot only.
- `CLICK_THRESHOLD = 0.14`: a click is correct within 14% of the screen. The AndroidControl paper instead matches UI elements.
- `input_text` and `open_app` need an exact match after lowercasing.
- Model ids in `MODELS`, especially which SmolVLM 2.2B release you want.
- `USE_AUGMENTATION = False`. Setting it to True adds mild color and blur changes only.

## Tested so far

- `prepare`, `subsets`, action scoring, `grid --dry_run` and `summarize` ran on real AndroidControl records and on fake predictions.
- LoRA layer selection was checked on small dummy Qwen3-VL and SmolVLM models.
- Training and evaluation have **not** run on a GPU yet. Start with the pipeline check above.
