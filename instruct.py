from transformers import Trainer, TrainingArguments, TrainerCallback
from lumenspark import LumensparkModel
from datasets import load_dataset
import torch

# ----------------------------
# Config
# ----------------------------

# Pretrained weights on the Hugging Face Hub
BASE_MODEL_ID = "anto18671/lumenspark"
WEIGHTS_CACHE_DIR = "./lumenspark_weights"

# Instruction dataset (columns: instruction, input, output)
DATASET_ID = "yahma/alpaca-cleaned"
EVAL_FRACTION = 0.01
DATASET_NUM_PROC = 8
SEED = 42

# Sequence length (clamped to the model's position embedding size)
MAX_LENGTH = 768

# Prompt template (GPT-2 tokenizer has no chat special tokens, so plain-text markers are used)
PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)

# Training hyperparameters
OUTPUT_DIR = "./lumenspark-instruct"
BATCH_SIZE = 16
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-2
EPOCHS = 3
WARMUP_RATIO = 0.03
LR_SCHEDULER = "cosine"
MAX_GRAD_NORM = 1.0
BF16 = True
LOGGING_STEPS = 25
EVAL_STEPS = 500
SAVE_STEPS = 500
SAVE_TOTAL_LIMIT = 3
DATALOADER_WORKERS = 4

# Sample generation during training
SAMPLE_INTERVAL = 500
SAMPLE_MAX_NEW_TOKENS = 128
SAMPLE_TEMPERATURE = 0.7
SAMPLE_TOP_K = 50
SAMPLE_TOP_P = 0.9
SAMPLE_REPETITION_PENALTY = 1.1
SAMPLE_INSTRUCTIONS = [
    "Give three tips for staying healthy.",
    "Explain what a neural network is in simple terms.",
    "Write a short poem about the ocean.",
    "What is the capital of France?",
]

# Optional: push the final model to the Hub
PUSH_TO_HUB = False
HUB_REPO_ID = "anto18671/lumenspark-instruct"

# ----------------------------
# Prompt Formatting
# ----------------------------

def build_prompt(instruction, context):
    """
    Fill the Alpaca-style prompt template, with or without an input section.
    """
    if context and context.strip():
        return PROMPT_WITH_INPUT.format(instruction=instruction.strip(), input=context.strip())
    return PROMPT_NO_INPUT.format(instruction=instruction.strip())

# ----------------------------
# Tokenization with Prompt Masking
# ----------------------------

def tokenize_example(example, tokenizer, max_length):
    """
    Tokenize prompt and response separately so the loss is only computed on the response.
    Prompt tokens get label -100 (ignored by CrossEntropyLoss). An EOS token closes the response
    so the model learns when to stop.
    """
    prompt = build_prompt(example["instruction"], example.get("input", ""))
    prompt_ids = tokenizer.encode(prompt)
    response_ids = tokenizer.encode(example["output"].strip()) + [tokenizer.eos_token_id]

    input_ids = (prompt_ids + response_ids)[:max_length]
    labels = ([-100] * len(prompt_ids) + response_ids)[:max_length]

    return {"input_ids": input_ids, "labels": labels}

def has_response_tokens(example):
    """
    Drop examples whose prompt alone fills the context (nothing left to learn from).
    """
    return any(label != -100 for label in example["labels"])

# ----------------------------
# Data Collator (right padding)
# ----------------------------

class InstructCollator:
    """
    Pads a batch to its longest sequence. Padding uses EOS for input_ids, 0 for the attention
    mask and -100 for labels, so padded positions never contribute to the loss.
    """
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        batch_max = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attention_mask = [], [], []
        for f in features:
            pad = batch_max - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attention_mask.append([1] * len(f["input_ids"]) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

# ----------------------------
# Callback: Sample Generations
# ----------------------------

class SampleGenerationCallback(TrainerCallback):
    """
    Periodically prints the model's answers to a few fixed instructions.
    """
    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step > 0 and state.global_step % SAMPLE_INTERVAL == 0 and state.is_world_process_zero:
            generate_samples(model)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        if state.is_world_process_zero:
            generate_samples(model)

def generate_samples(model):
    """
    Generate a response for each sample instruction and print only the response part.
    """
    was_training = model.training
    model.eval()
    print("\n" + "=" * 60)
    for instruction in SAMPLE_INSTRUCTIONS:
        prompt = build_prompt(instruction, "")
        prompt_len = len(model.tokenizer.encode(prompt))
        with torch.no_grad():
            text = model.generate(
                prompt,
                max_length=min(prompt_len + SAMPLE_MAX_NEW_TOKENS, model.config.seq_length),
                min_length=1,
                temperature=SAMPLE_TEMPERATURE,
                top_k=SAMPLE_TOP_K,
                top_p=SAMPLE_TOP_P,
                repetition_penalty=SAMPLE_REPETITION_PENALTY,
            )
        response = text[len(prompt):].replace(model.tokenizer.eos_token, "").strip()
        print(f"### Instruction: {instruction}\n### Response: {response}\n" + "-" * 60)
    print("=" * 60 + "\n")
    if was_training:
        model.train()

# ----------------------------
# Utility: Parameter Count
# ----------------------------

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters: {total:,}")
    print(f"Trainable Parameters: {trainable:,}")

# ----------------------------
# Main
# ----------------------------

def main():
    # ----------------------------
    # Download Pretrained Weights from Hugging Face
    # ----------------------------

    print(f"Downloading pretrained weights from {BASE_MODEL_ID}...")
    model = LumensparkModel.from_pretrained(BASE_MODEL_ID, cache_dir=WEIGHTS_CACHE_DIR)
    tokenizer = model.tokenizer
    tokenizer.pad_token = tokenizer.eos_token
    count_parameters(model)

    max_length = min(MAX_LENGTH, model.config.seq_length)

    # ----------------------------
    # Load and Tokenize Instruction Dataset
    # ----------------------------

    print(f"Loading dataset {DATASET_ID}...")
    dataset = load_dataset(DATASET_ID, split="train")
    dataset = dataset.train_test_split(test_size=EVAL_FRACTION, seed=SEED)

    tokenized = dataset.map(
        tokenize_example,
        fn_kwargs={"tokenizer": tokenizer, "max_length": max_length},
        remove_columns=dataset["train"].column_names,
        num_proc=DATASET_NUM_PROC,
        desc="Tokenizing",
    )
    tokenized = tokenized.filter(has_response_tokens, num_proc=DATASET_NUM_PROC, desc="Filtering")
    print(f"Train examples: {len(tokenized['train']):,} | Eval examples: {len(tokenized['test']):,}")

    # ----------------------------
    # Training Arguments
    # ----------------------------

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_RATIO,  # a float < 1 is a ratio of total steps in transformers >= 5
        lr_scheduler_type=LR_SCHEDULER,
        max_grad_norm=MAX_GRAD_NORM,
        bf16=BF16,
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        prediction_loss_only=True,
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        dataloader_num_workers=DATALOADER_WORKERS,
        remove_unused_columns=False,
        train_sampling_strategy="group_by_length",
        ddp_find_unused_parameters=False,
        report_to="none",
        seed=SEED,
        run_name="Lumenspark-Instruct-SFT",
    )

    # ----------------------------
    # Trainer
    # ----------------------------

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        data_collator=InstructCollator(tokenizer.eos_token_id),
        callbacks=[SampleGenerationCallback()],
    )

    print("Starting instruction fine-tuning...")
    trainer.train()

    # ----------------------------
    # Save (config.json + model.safetensors, same layout as the base repo)
    # ----------------------------

    if trainer.is_world_process_zero():
        print(f"Saving final model to {OUTPUT_DIR}/final...")
        model.save_pretrained(f"{OUTPUT_DIR}/final", safe_serialization=True)
        tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")

        if PUSH_TO_HUB:
            print(f"Pushing to {HUB_REPO_ID}...")
            model.push_to_hub(HUB_REPO_ID, safe_serialization=True)
            tokenizer.push_to_hub(HUB_REPO_ID)

    print("Fine-tuning complete.")

# ----------------------------
# Entry Point
# ----------------------------

if __name__ == "__main__":
    print("CUDA Available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU Name:", torch.cuda.get_device_name(0))
    main()
