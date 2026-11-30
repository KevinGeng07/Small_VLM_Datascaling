"""
model_utils.py

Everything that touches a model or its processor:

  - loading a model + processor from Hugging Face
  - adding LoRA adapters (language model + projector; vision encoder frozen)
  - turning examples into a training batch (with the loss only on the answer)
  - generating answers for evaluation

Both SmolVLM and Qwen3-VL are loaded with the same standard Hugging Face
classes (AutoProcessor and AutoModelForImageTextToText), so the same code
works for every model in the experiment.
"""

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

import actions
import config


# -----------------------------------------------------------------------------
# Device
# -----------------------------------------------------------------------------

def get_device():
    """Use the GPU if there is one, otherwise the CPU (CPU is only for debugging)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# -----------------------------------------------------------------------------
# Loading
# -----------------------------------------------------------------------------

def load_model_and_processor(model_nickname):
    """
    Load the base model and its processor.

    `model_nickname` is one of the keys in config.MODEL_IDS, e.g. "qwen3vl-2b".
    The model is loaded in bfloat16, which halves memory compared to float32
    and is the standard precision for fine-tuning these models.
    """
    model_id = config.MODEL_IDS[model_nickname]
    print("Loading", model_nickname, "from", model_id)

    processor = AutoProcessor.from_pretrained(model_id)

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
    )
    model.to(get_device())

    return model, processor


def load_model_for_evaluation(model_nickname, adapter_folder=None):
    """
    Load a model for evaluation.
      - adapter_folder = None  -> the base model, zero-shot.
      - adapter_folder = path  -> the base model plus a trained LoRA adapter.
    """
    model, processor = load_model_and_processor(model_nickname)

    if adapter_folder is not None:
        print("Loading LoRA adapter from", adapter_folder)
        model = PeftModel.from_pretrained(model, adapter_folder)
        # Merging the adapter into the base weights makes generation a bit faster.
        model = model.merge_and_unload()

    model.eval()
    return model, processor


# -----------------------------------------------------------------------------
# LoRA
# -----------------------------------------------------------------------------

def find_lora_target_module_names(model):
    """
    Return the full names of every Linear layer that should get a LoRA adapter.

    A Linear layer is chosen if its name contains one of the words in
    config.LORA_LANGUAGE_MODEL_KEYWORDS (the language model) or
    config.LORA_PROJECTOR_KEYWORDS (the vision-to-text projector).
    The output layer (lm_head) is never chosen.
    Everything else, including the whole vision encoder, stays frozen.
    """
    language_model_names = []
    projector_names = []

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if "lm_head" in name:
            continue

        is_language_model = False
        for keyword in config.LORA_LANGUAGE_MODEL_KEYWORDS:
            if keyword in name:
                is_language_model = True

        is_projector = False
        for keyword in config.LORA_PROJECTOR_KEYWORDS:
            if keyword in name:
                is_projector = True

        if is_language_model:
            language_model_names.append(name)
        elif is_projector:
            projector_names.append(name)

    # Print what we found, so you can check that it makes sense.
    print("LoRA targets: " + str(len(language_model_names)) + " language-model Linear layers, "
          + str(len(projector_names)) + " projector Linear layers.")
    if len(projector_names) > 0:
        print("  projector layers:", projector_names[:6], "..." if len(projector_names) > 6 else "")
    if len(language_model_names) == 0:
        raise RuntimeError(
            "No language-model layers matched config.LORA_LANGUAGE_MODEL_KEYWORDS. "
            "Print the model (print(model)) to see its layer names and update config.py."
        )

    return language_model_names + projector_names


def add_lora_adapters(model):
    """
    Wrap the model with LoRA adapters. After this call, only the LoRA weights
    are trainable; all original weights (including the vision encoder) are frozen.
    """
    target_module_names = find_lora_target_module_names(model)

    lora_config = LoraConfig(
        r=config.LORA_RANK,
        lora_alpha=config.LORA_ALPHA,
        lora_dropout=config.LORA_DROPOUT,
        target_modules=target_module_names,
        bias="none",
    )
    model = get_peft_model(model, lora_config)

    # Prints something like "trainable params: 9,000,000 || all params: 2,000,000,000".
    model.print_trainable_parameters()
    return model


# -----------------------------------------------------------------------------
# Building the text the model sees
# -----------------------------------------------------------------------------

def build_chat_messages(example, include_answer):
    """
    Build the chat in the standard Hugging Face "messages" format:
        user:      [screenshot] + prompt
        assistant: target action text   (only if include_answer is True)
    """
    prompt = actions.build_prompt(example)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    if include_answer:
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": example["target_text"]},
                ],
            }
        )

    return messages


def build_prompt_text(processor, example):
    """The chat text up to and including the start of the assistant's turn."""
    messages = build_chat_messages(example, include_answer=False)
    return processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def build_full_text(processor, example):
    """The chat text including the assistant's answer (used for training)."""
    messages = build_chat_messages(example, include_answer=True)
    return processor.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)


def move_batch_to_device(batch, device):
    """
    Move every tensor in the batch to the GPU. Floating-point tensors (the
    pixel values) are also cast to bfloat16 to match the model's weights.
    Integer tensors (token ids, masks) keep their type.
    """
    moved = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            if torch.is_floating_point(value):
                moved[key] = value.to(device=device, dtype=torch.bfloat16)
            else:
                moved[key] = value.to(device=device)
        else:
            moved[key] = value
    return moved


# -----------------------------------------------------------------------------
# Training batches
# -----------------------------------------------------------------------------

def build_training_batch(processor, examples, images):
    """
    Turn a list of examples (and their already-loaded screenshots) into one
    batch of tensors for training.

    The important part is the LABELS. We only want the model to learn to write
    the ANSWER, not to repeat the prompt or the image tokens. So we set the label
    of every prompt token and every padding token to -100, which tells PyTorch's
    cross-entropy loss to ignore that position.

    How we find the answer tokens:
      1. Build the full chat text (prompt + answer) and the prompt-only text.
      2. The answer part is whatever comes after the prompt text.
      3. Tokenize just that answer part to learn how many tokens it has (k).
      4. With right-padding, the real tokens of row i fill positions
         0 .. length_i - 1, so the answer is the last k real tokens.
    """
    full_texts = []
    answer_token_counts = []

    for example in examples:
        prompt_text = build_prompt_text(processor, example)
        full_text = build_full_text(processor, example)

        if not full_text.startswith(prompt_text):
            # This should not happen with the SmolVLM or Qwen3-VL chat templates.
            # If you switch to another model and see this, print both texts
            # and compare them.
            raise RuntimeError("The full chat text does not start with the prompt text. Check the chat template.")

        answer_text = full_text[len(prompt_text):]
        answer_token_ids = processor.tokenizer(answer_text, add_special_tokens=False)["input_ids"]

        full_texts.append(full_text)
        answer_token_counts.append(len(answer_token_ids))

    # Padding goes on the RIGHT for training, so real tokens start at position 0.
    processor.tokenizer.padding_side = "right"

    # Each example has exactly one image, so we pass a list of one-image lists.
    images_per_example = [[image] for image in images]

    batch = processor(
        text=full_texts,
        images=images_per_example,
        padding=True,
        return_tensors="pt",
    )

    # Start with labels = input ids, then hide everything except the answer.
    labels = torch.full_like(batch["input_ids"], fill_value=-100)
    real_token_counts = batch["attention_mask"].sum(dim=1)

    for row in range(len(examples)):
        real_length = int(real_token_counts[row])
        answer_length = answer_token_counts[row]
        answer_start = real_length - answer_length
        labels[row, answer_start:real_length] = batch["input_ids"][row, answer_start:real_length]

    batch["labels"] = labels
    return batch


# -----------------------------------------------------------------------------
# Generation (evaluation)
# -----------------------------------------------------------------------------

def generate_answers(model, processor, examples, images):
    """
    Generate one answer string per example (greedy decoding, no sampling).
    Returns a list of strings, in the same order as `examples`.
    """
    prompt_texts = []
    for example in examples:
        prompt_texts.append(build_prompt_text(processor, example))

    # Padding goes on the LEFT for generation, so every row's prompt ends at
    # the same position and the new tokens line up.
    processor.tokenizer.padding_side = "left"

    images_per_example = [[image] for image in images]
    batch = processor(
        text=prompt_texts,
        images=images_per_example,
        padding=True,
        return_tensors="pt",
    )
    batch = move_batch_to_device(batch, get_device())

    with torch.no_grad():
        output_ids = model.generate(
            **batch,
            max_new_tokens=config.MAX_NEW_TOKENS,
            do_sample=False,
        )

    # The output contains the prompt tokens followed by the new tokens.
    # Keep only the new tokens.
    prompt_length = batch["input_ids"].shape[1]
    new_token_ids = output_ids[:, prompt_length:]

    answers = processor.batch_decode(new_token_ids, skip_special_tokens=True)
    answers = [answer.strip() for answer in answers]
    return answers
