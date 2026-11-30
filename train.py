"""
train.py

STEP 3 of the pipeline. One call = one training run (one model, one N, one seed).

What it does
------------
1. Loads the base model and adds LoRA adapters (language model + projector;
   the vision encoder stays frozen).
2. Loads the training subset for budget N (made by make_subsets.py) and the
   validation split (made by prepare_data.py).
3. Trains with a plain PyTorch loop for up to config.NUM_EPOCHS epochs.
4. Runs validation config.VALIDATIONS_PER_EPOCH times per epoch, logs the
   validation curve, saves the adapter whenever validation improves, and stops
   early if validation has not improved for config.EARLY_STOPPING_PATIENCE rounds.

It writes, inside checkpoints/<run_name>/:
    best_adapter/        the LoRA weights from the best validation round
    train_log.jsonl      training loss every few steps + every validation round
    run_info.json        all settings used, plus the validation history

The test set is NOT touched here. Run evaluate.py afterwards for test numbers.

How to run
----------
    python train.py --model smolvlm-256m --budget 100 --seed 0

    # override a hyperparameter for one run (e.g. during tuning at N = 1k):
    python train.py --model qwen3vl-2b --budget 1000 --seed 0 --learning_rate 2e-4 --run_name_suffix _lr2e-4

Why a hand-written loop instead of the Hugging Face Trainer?
-----------------------------------------------------------
So that every step (forward, backward, optimizer step, validation, saving) is
visible in this one file and easy to change.
"""

import argparse
import math
import os
import time

import torch
from transformers import get_cosine_schedule_with_warmup, set_seed

import config
import data_utils
import evaluate
import make_subsets
import model_utils


def parse_arguments():
    parser = argparse.ArgumentParser(description="Fine-tune one small VLM with LoRA on N AndroidControl steps.")
    parser.add_argument("--model", type=str, required=True, help="A nickname from config.MODEL_IDS.")
    parser.add_argument("--budget", type=int, required=True, help="N, the number of real training steps.")
    parser.add_argument("--seed", type=int, default=0, help="TRAINING seed (LoRA init, data order, dropout).")
    parser.add_argument("--data_seed", type=int, default=config.DATA_SEED, help="DATA seed (which subset).")
    parser.add_argument("--strategy", type=str, default=config.SUBSET_STRATEGY, help="Subset strategy.")

    # Hyperparameters. Defaults come from config.py.
    parser.add_argument("--learning_rate", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--num_epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=config.PER_DEVICE_BATCH_SIZE)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=config.GRADIENT_ACCUMULATION_STEPS)
    parser.add_argument(
        "--selection_metric", type=str, default=config.VALIDATION_SELECTION_METRIC, choices=["loss", "accuracy"]
    )

    # Augmentation is OFF unless you pass --augment (or set it in config.py).
    parser.add_argument("--augment", action="store_true", default=config.USE_AUGMENTATION)

    parser.add_argument(
        "--run_name_suffix",
        type=str,
        default="",
        help="Extra text added to the run name, e.g. '_lr2e-4' when tuning, so runs do not overwrite each other.",
    )
    return parser.parse_args()


# -----------------------------------------------------------------------------
# Validation
# -----------------------------------------------------------------------------

def compute_validation_loss(model, processor, validation_examples, batch_size):
    """
    Average cross-entropy loss on the answer tokens of the validation set.
    This is cheap (no text generation), so we always compute it.
    """
    model.eval()
    device = model_utils.get_device()

    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for start in range(0, len(validation_examples), batch_size):
            batch_examples = validation_examples[start : start + batch_size]
            batch_images = [data_utils.load_screenshot(example) for example in batch_examples]
            batch = model_utils.build_training_batch(processor, batch_examples, batch_images)
            batch = model_utils.move_batch_to_device(batch, device)
            outputs = model(**batch)
            total_loss = total_loss + outputs.loss.item()
            total_batches = total_batches + 1

    model.train()
    return total_loss / max(1, total_batches)


def compute_validation_accuracy(model, processor, validation_examples):
    """
    Action accuracy on the validation set (needs text generation, so slower).
    Uses exactly the same scoring code as the final test evaluation.
    """
    model.eval()
    # Generation needs the key/value cache, which is turned off during
    # training with gradient checkpointing. Turn it on just for this.
    model.config.use_cache = True
    predictions = evaluate.predict_and_score(model, processor, validation_examples, config.EVAL_BATCH_SIZE)
    model.config.use_cache = False
    model.train()
    return sum(p["correct"] for p in predictions) / max(1, len(predictions))


def run_validation(model, processor, validation_examples, args):
    """
    Run one validation round. Returns a dict with the loss (always) and the
    accuracy (only if it is the selection metric), plus the "score" used for
    early stopping, where HIGHER IS ALWAYS BETTER.
    """
    result = {}
    result["validation_loss"] = compute_validation_loss(model, processor, validation_examples, args.batch_size)

    if args.selection_metric == "accuracy":
        result["validation_accuracy"] = compute_validation_accuracy(model, processor, validation_examples)
        result["score"] = result["validation_accuracy"]
    else:
        # Lower loss is better, so we use the negative loss as the score.
        result["score"] = -result["validation_loss"]

    return result


# -----------------------------------------------------------------------------
# Main training function
# -----------------------------------------------------------------------------

def main():
    args = parse_arguments()

    # ---- Run name and output folder -----------------------------------------
    run_name = data_utils.make_run_name(args.model, args.budget, args.seed, args.strategy, args.data_seed)
    run_name = run_name + args.run_name_suffix
    output_folder = data_utils.checkpoint_folder(run_name)
    best_adapter_folder = os.path.join(output_folder, "best_adapter")
    log_path = os.path.join(output_folder, "train_log.jsonl")
    os.makedirs(output_folder, exist_ok=True)
    print("Run name:", run_name)

    # ---- Seeds ---------------------------------------------------------------
    # set_seed seeds Python's `random`, NumPy and PyTorch (CPU and GPU) at once.
    # This controls LoRA initialization, dropout and the training data order.
    # It does NOT control which examples are in the subset (that is the data seed).
    set_seed(args.seed)
    order_rng = data_utils.make_random_generator(args.seed)
    augmentation_rng = data_utils.make_random_generator(args.seed + 1000)

    # ---- Data ----------------------------------------------------------------
    train_path = make_subsets.subset_file_path(args.budget, args.strategy, args.data_seed)
    train_examples = data_utils.read_jsonl(train_path)
    validation_examples = data_utils.read_jsonl(data_utils.split_file_path("validation"))
    print("Training examples:", len(train_examples), "from", train_path)
    print("Validation examples:", len(validation_examples))
    if len(train_examples) != args.budget:
        raise RuntimeError("Expected " + str(args.budget) + " training examples, found " + str(len(train_examples)))

    # ---- Model + LoRA --------------------------------------------------------
    model, processor = model_utils.load_model_and_processor(args.model)
    device = model_utils.get_device()

    if config.USE_GRADIENT_CHECKPOINTING:
        # Recompute activations during the backward pass instead of storing them.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model.config.use_cache = False  # the cache is only useful for generation

    model = model_utils.add_lora_adapters(model)
    model.train()

    # ---- Optimizer and learning-rate schedule --------------------------------
    trainable_parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.learning_rate, weight_decay=config.WEIGHT_DECAY)

    examples_per_optimizer_step = args.batch_size * args.gradient_accumulation_steps
    optimizer_steps_per_epoch = math.ceil(len(train_examples) / examples_per_optimizer_step)
    total_optimizer_steps = optimizer_steps_per_epoch * args.num_epochs
    warmup_steps = int(round(config.WARMUP_FRACTION * total_optimizer_steps))

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
    )

    # Validate every this many optimizer steps.
    validate_every = max(1, optimizer_steps_per_epoch // config.VALIDATIONS_PER_EPOCH)

    print("Optimizer steps per epoch:", optimizer_steps_per_epoch)
    print("Total optimizer steps (if no early stop):", total_optimizer_steps)
    print("Validating every", validate_every, "optimizer steps")
    print("Augmentation:", "ON" if args.augment else "OFF")

    # Save all settings now, so even a crashed run records what it was doing.
    run_info = {
        "run_name": run_name,
        "model": args.model,
        "model_id": config.MODEL_IDS[args.model],
        "budget": args.budget,
        "train_seed": args.seed,
        "data_seed": args.data_seed,
        "subset_strategy": args.strategy,
        "learning_rate": args.learning_rate,
        "weight_decay": config.WEIGHT_DECAY,
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "lora_rank": config.LORA_RANK,
        "lora_alpha": config.LORA_ALPHA,
        "lora_dropout": config.LORA_DROPOUT,
        "instruction_level": config.INSTRUCTION_LEVEL,
        "max_image_side": config.MAX_IMAGE_SIDE,
        "augmentation": args.augment,
        "selection_metric": args.selection_metric,
        "early_stopping_patience": config.EARLY_STOPPING_PATIENCE,
        "validation_history": [],
        "finished": False,
    }
    data_utils.write_json(run_info, os.path.join(output_folder, "run_info.json"))

    # Start a fresh log file for this run.
    log_records = []

    # ---- Training loop -------------------------------------------------------
    best_score = -math.inf
    rounds_without_improvement = 0
    global_step = 0          # number of optimizer steps taken so far
    stop_training = False
    running_loss = 0.0       # for printing a smoothed training loss
    running_loss_count = 0
    start_time = time.time()

    for epoch in range(args.num_epochs):
        # A new random order of the training examples for every epoch.
        order = list(range(len(train_examples)))
        order_rng.shuffle(order)

        # Group the shuffled indices into mini-batches.
        mini_batches = []
        for start in range(0, len(order), args.batch_size):
            mini_batches.append(order[start : start + args.batch_size])

        optimizer.zero_grad()

        for mini_batch_number, indices in enumerate(mini_batches):
            batch_examples = [train_examples[i] for i in indices]

            # Load screenshots (and augment them if turned on).
            batch_images = []
            for example in batch_examples:
                image = data_utils.load_screenshot(example)
                if args.augment:
                    image = data_utils.augment_screenshot(image, augmentation_rng)
                batch_images.append(image)

            batch = model_utils.build_training_batch(processor, batch_examples, batch_images)
            batch = model_utils.move_batch_to_device(batch, device)

            # Forward pass. Passing "labels" makes the model compute the loss.
            outputs = model(**batch)
            loss = outputs.loss

            # Divide by the accumulation steps so the summed gradients equal
            # the gradient of the average loss over the effective batch.
            (loss / args.gradient_accumulation_steps).backward()

            running_loss = running_loss + loss.item()
            running_loss_count = running_loss_count + 1

            # Take an optimizer step every `gradient_accumulation_steps`
            # mini-batches, and always at the end of the epoch.
            is_last_mini_batch = mini_batch_number == len(mini_batches) - 1
            if (mini_batch_number + 1) % args.gradient_accumulation_steps == 0 or is_last_mini_batch:
                torch.nn.utils.clip_grad_norm_(trainable_parameters, config.MAX_GRAD_NORM)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step = global_step + 1

                # Print and log the training loss every 10 optimizer steps.
                if global_step % 10 == 0 or global_step == 1:
                    average_loss = running_loss / running_loss_count
                    elapsed_minutes = (time.time() - start_time) / 60.0
                    print(
                        "epoch " + str(epoch + 1) + "  step " + str(global_step) + "/" + str(total_optimizer_steps)
                        + "  train loss " + format(average_loss, ".4f")
                        + "  lr " + format(scheduler.get_last_lr()[0], ".2e")
                        + "  " + format(elapsed_minutes, ".1f") + " min"
                    )
                    log_records.append(
                        {"type": "train", "epoch": epoch + 1, "step": global_step,
                         "train_loss": average_loss, "learning_rate": scheduler.get_last_lr()[0]}
                    )
                    running_loss = 0.0
                    running_loss_count = 0

                # ---- Validation, checkpointing and early stopping ----------
                is_end_of_epoch = is_last_mini_batch
                if global_step % validate_every == 0 or is_end_of_epoch:
                    validation = run_validation(model, processor, validation_examples, args)
                    validation["epoch"] = epoch + 1
                    validation["step"] = global_step

                    message = "  validation loss " + format(validation["validation_loss"], ".4f")
                    if "validation_accuracy" in validation:
                        message = message + "  validation accuracy " + format(validation["validation_accuracy"], ".4f")

                    if validation["score"] > best_score:
                        best_score = validation["score"]
                        rounds_without_improvement = 0
                        # save_pretrained on a PEFT model saves only the LoRA weights (small).
                        model.save_pretrained(best_adapter_folder)
                        validation["saved_as_best"] = True
                        message = message + "  (new best, saved)"
                    else:
                        rounds_without_improvement = rounds_without_improvement + 1
                        validation["saved_as_best"] = False
                        message = message + "  (no improvement for " + str(rounds_without_improvement) + " round(s))"

                    print(message)
                    validation["type"] = "validation"
                    log_records.append(validation)
                    run_info["validation_history"].append(validation)
                    data_utils.write_jsonl(log_records, log_path)
                    data_utils.write_json(run_info, os.path.join(output_folder, "run_info.json"))

                    if rounds_without_improvement >= config.EARLY_STOPPING_PATIENCE:
                        print("Early stopping: validation has not improved for",
                              rounds_without_improvement, "rounds.")
                        stop_training = True
                        break

        if stop_training:
            break

    # ---- Finish --------------------------------------------------------------
    run_info["finished"] = True
    run_info["optimizer_steps_taken"] = global_step
    run_info["best_validation_score"] = best_score
    run_info["training_minutes"] = (time.time() - start_time) / 60.0
    data_utils.write_json(run_info, os.path.join(output_folder, "run_info.json"))
    data_utils.write_jsonl(log_records, log_path)

    # An empty marker file that says "this run finished". run_grid.py looks for
    # it to decide whether a run can be skipped. (The best_adapter folder alone
    # is not enough, because it is written during training and a crashed run
    # would also have one.)
    with open(os.path.join(output_folder, "FINISHED"), "w") as f:
        f.write("finished\n")

    print("Done. Best adapter saved in", best_adapter_folder)
    print("Next: python evaluate.py --model " + args.model + " --run_name " + run_name)


if __name__ == "__main__":
    main()
