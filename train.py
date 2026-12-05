"""
train.py: one LoRA training run (one model, one budget N, one training seed).

A plain PyTorch loop, written out step by step:
  load the subset -> add LoRA (language model + projector, vision frozen) ->
  train up to NUM_EPOCHS epochs -> validation loss after each epoch ->
  keep the best adapter -> stop early after PATIENCE epochs without improvement.

The test set is never used here; run evaluate.py afterwards.
"""

import math
import os
import random
import time

import config
from data import augment, load_screenshot, read_jsonl, run_name, subset_path, write_json
from model import load_model, make_training_batch, to_device


def train(model_nickname, n, seed, learning_rate):
    """
    Plain PyTorch loop: LoRA on language model + projector, up to config.NUM_EPOCHS epochs,
    validation loss after every epoch, keep the best adapter, stop after config.PATIENCE bad epochs.
    The test set is never touched here.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import get_cosine_schedule_with_warmup, set_seed

    name = run_name(model_nickname, n, seed, learning_rate)
    out_dir = os.path.join(config.CHECKPOINT_DIR, name)
    set_seed(seed)                    # LoRA init, dropout (the data seed is separate)
    rng = random.Random(seed)         # data order + augmentation

    train_set = read_jsonl(subset_path(n))
    val_set = read_jsonl(os.path.join(config.DATA_DIR, "validation.jsonl"))
    model, processor = load_model(model_nickname)

    # LoRA on every Linear layer whose name has a language-model or projector keyword.
    # The vision encoder matches none of the keywords, so it stays frozen.
    targets = [name_ for name_, module in model.named_modules()
               if isinstance(module, torch.nn.Linear) and "lm_head" not in name_
               and any(keyword in name_ for keyword in config.LORA_KEYWORDS)]
    print("LoRA on", len(targets), "Linear layers")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=config.LORA_RANK, lora_alpha=config.LORA_ALPHA, lora_dropout=config.LORA_DROPOUT,
                                             target_modules=targets))
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=config.WEIGHT_DECAY)
    steps_per_epoch = math.ceil(len(train_set) / (config.BATCH_SIZE * config.GRAD_ACCUM_STEPS))
    scheduler = get_cosine_schedule_with_warmup(optimizer, round(config.WARMUP_FRACTION * steps_per_epoch * config.NUM_EPOCHS),
                                                steps_per_epoch * config.NUM_EPOCHS)

    history = []
    best_loss = float("inf")
    bad_epochs = 0
    start_time = time.time()
    for epoch in range(1, config.NUM_EPOCHS + 1):
        # ---- one epoch of training ----
        model.train()
        order = list(range(len(train_set)))
        rng.shuffle(order)
        batches = [order[i:i + config.BATCH_SIZE] for i in range(0, len(order), config.BATCH_SIZE)]
        epoch_losses = []
        for b, indices in enumerate(batches):
            examples = [train_set[i] for i in indices]
            images = [load_screenshot(e) for e in examples]
            if config.USE_AUGMENTATION:
                images = [augment(image, rng) for image in images]
            batch = to_device(make_training_batch(processor, examples, images), model.device)
            loss = model(**batch).loss
            (loss / config.GRAD_ACCUM_STEPS).backward()
            epoch_losses.append(loss.item())
            if (b + 1) % config.GRAD_ACCUM_STEPS == 0 or b == len(batches) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        # ---- validation loss (cheap: no generation) ----
        model.eval()
        val_losses = []
        with torch.no_grad():
            for i in range(0, len(val_set), config.BATCH_SIZE):
                examples = val_set[i:i + config.BATCH_SIZE]
                batch = make_training_batch(processor, examples, [load_screenshot(e) for e in examples])
                val_losses.append(model(**to_device(batch, model.device)).loss.item())
        val_loss = sum(val_losses) / len(val_losses)
        train_loss = sum(epoch_losses) / len(epoch_losses)

        improved = val_loss < best_loss
        if improved:
            best_loss, bad_epochs = val_loss, 0
            model.save_pretrained(os.path.join(out_dir, "best_adapter"))   # LoRA weights only
        else:
            bad_epochs += 1
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "saved": improved})
        print("epoch", epoch, "train loss", round(train_loss, 4), "val loss", round(val_loss, 4),
              "(saved)" if improved else "", round((time.time() - start_time) / 60, 1), "min")
        write_json({"model": model_nickname, "n": n, "seed": seed, "data_seed": config.DATA_SEED,
                    "learning_rate": learning_rate, "augmentation": config.USE_AUGMENTATION,
                    "instruction_level": config.INSTRUCTION_LEVEL, "history": history},
                   os.path.join(out_dir, "log.json"))
        if bad_epochs >= config.PATIENCE:
            print("early stop")
            break

    open(os.path.join(out_dir, "FINISHED"), "w").close()   # lets `grid` skip finished runs
