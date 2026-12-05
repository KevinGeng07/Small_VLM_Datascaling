"""
model.py: everything that touches a model, using standard Hugging Face classes.

  - load_model(): base model (+ optional trained LoRA adapter) and its processor
  - chat_text(): the chat-formatted text for one example
  - make_training_batch(): tokenized batch with the loss only on the answer
  - predict(): greedy generation + scoring, used by evaluate.py
"""

import config
from actions import build_prompt, is_correct, parse_output
from data import load_screenshot


def load_model(model_nickname, adapter_dir=None):
    """Load a model + processor in bfloat16 with standard Hugging Face classes."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(config.MODELS[model_nickname])
    model = AutoModelForImageTextToText.from_pretrained(config.MODELS[model_nickname], dtype=torch.bfloat16)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    if adapter_dir is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
    return model, processor


def chat_text(processor, example, with_answer):
    """The standard chat format: user = [image] + prompt, assistant = target action (training only)."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": build_prompt(example)}]}]
    if with_answer:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": example["target_text"]}]})
    return processor.apply_chat_template(messages, add_generation_prompt=not with_answer, tokenize=False)


def to_device(batch, device):
    """Move tensors to the GPU; float tensors (pixels) become bfloat16 to match the model."""
    import torch
    return {k: (v.to(device, dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to(device))
            for k, v in batch.items()}


def make_training_batch(processor, examples, images):
    """
    Tokenize prompt + answer. The loss should only be on the ANSWER tokens, so every other
    label is set to -100 (ignored by the loss). With right padding the answer is the last
    k real tokens of each row, where k = number of tokens in the answer part of the text.
    """
    import torch
    texts, answer_lengths = [], []
    for example in examples:
        prompt = chat_text(processor, example, with_answer=False)
        full = chat_text(processor, example, with_answer=True)
        assert full.startswith(prompt), "chat template: full text should start with the prompt"
        texts.append(full)
        answer_lengths.append(len(processor.tokenizer(full[len(prompt):], add_special_tokens=False)["input_ids"]))

    processor.tokenizer.padding_side = "right"
    batch = processor(text=texts, images=[[image] for image in images], padding=True, return_tensors="pt")
    labels = torch.full_like(batch["input_ids"], -100)
    for row, real_length in enumerate(batch["attention_mask"].sum(dim=1).tolist()):
        start = real_length - answer_lengths[row]
        labels[row, start:real_length] = batch["input_ids"][row, start:real_length]
    batch["labels"] = labels
    return batch


def predict(model, processor, examples):
    """Greedy-decode one answer per example and score it. Returns one dict per example."""
    import torch
    model.eval()
    processor.tokenizer.padding_side = "left"   # so all prompts end at the same position
    results = []
    for start in range(0, len(examples), config.EVAL_BATCH_SIZE):
        chunk = examples[start:start + config.EVAL_BATCH_SIZE]
        batch = processor(text=[chat_text(processor, e, with_answer=False) for e in chunk],
                          images=[[load_screenshot(e)] for e in chunk], padding=True, return_tensors="pt")
        batch = to_device(batch, model.device)
        with torch.no_grad():
            output = model.generate(**batch, max_new_tokens=config.MAX_NEW_TOKENS, do_sample=False)
        answers = processor.batch_decode(output[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        for example, answer in zip(chunk, answers):
            predicted = parse_output(answer)
            results.append({"example_id": example["example_id"], "test_subsplits": example["test_subsplits"],
                            "output": answer.strip(), "predicted": predicted, "true": example["action"],
                            "correct": is_correct(predicted, example["action"])})
        print("  ", len(results), "/", len(examples), "accuracy so far",
              round(sum(r["correct"] for r in results) / len(results), 3))
    return results
