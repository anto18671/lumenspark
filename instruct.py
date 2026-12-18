from transformers import Trainer, TrainingArguments, TrainerCallback, GPT2TokenizerFast
from lumenspark import LumensparkModel
from datasets import load_dataset
import torch

# ----------------------------
# Config
# ----------------------------

# Pretrained weights on the Hugging Face Hub
BASE_MODEL_ID = "anto18671/lumenspark"
WEIGHTS_CACHE_DIR = "./lumenspark_weights"

# Chat dataset (column "messages": list of {"role": system|user|assistant, "content": str})
DATASET_ID = "HuggingFaceTB/smoltalk"
DATASET_CONFIG = "all"
EXCLUDE_SOURCES = []  # e.g. ["longalign", "apigen-80k"] to drop long-context / function-calling subsets
EVAL_MAX_EXAMPLES = 2000  # random subset of the 55k-row test split, to keep evaluation fast
DATASET_NUM_PROC = 8
SEED = 42

# Sequence length (clamped to the model's position embedding size)
MAX_LENGTH = 768

# Chat template (GPT-2 tokenizer has no chat special tokens, so plain-text role markers are used).
# Each assistant turn ends with EOS so the model learns when to stop.
ROLE_HEADERS = {
    "system": "### System:\n",
    "user": "### User:\n",
    "assistant": "### Assistant:\n",
}

# Training hyperparameters
OUTPUT_DIR = "./lumenspark-instruct"
BATCH_SIZE = 10
GRADIENT_ACCUMULATION = 4
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-2
EPOCHS = 1
WARMUP_RATIO = 0.03
LR_SCHEDULER = "cosine"
MAX_GRAD_NORM = 1.0
BF16 = True
LOGGING_STEPS = 25
EVAL_STEPS = 1000
SAVE_STEPS = 1000  # must be a multiple of EVAL_STEPS for best-checkpoint tracking
SAVE_TOTAL_LIMIT = 3  # the best checkpoint (lowest eval loss) is always kept on top of this
DATALOADER_WORKERS = 4

# Sample generation during training
SAMPLE_INTERVAL = 1000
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
# Prompt Formatting (inference)
# ----------------------------

def build_prompt(messages, eos_token):
    """
    Render a conversation as text, in the same format as training, ending with an open
    assistant header so the model writes the next reply. Past assistant turns are closed
    with the EOS token, exactly as in training.
    """
    text = ""
    for m in messages:
        if m["role"] == "assistant":
            text += ROLE_HEADERS["assistant"] + m["content"].strip() + eos_token
        else:
            text += ROLE_HEADERS[m["role"]] + m["content"].strip() + "\n"
    return text + ROLE_HEADERS["assistant"]

# ----------------------------
# Tokenization with Assistant-Only Loss
# ----------------------------

def tokenize_conversations(batch, tokenizer, max_length):
    """
    Tokenize each conversation segment by segment. Only assistant replies (and the EOS that
    closes them) are trained on; system/user turns and role headers get label -100, which
    CrossEntropyLoss ignores. Conversations longer than max_length are truncated on the right.
    """
    all_ids, all_labels = [], []
    for messages in batch["messages"]:
        segments, trainable = [], []
        for m in messages:
            if m["role"] not in ROLE_HEADERS:
                continue
            content = m["content"].strip()
            if m["role"] == "assistant":
                segments += [ROLE_HEADERS["assistant"], content]
                trainable += [False, True]
            else:
                segments.append(ROLE_HEADERS[m["role"]] + content + "\n")
                trainable.append(False)

        encoded = tokenizer(segments, add_special_tokens=False)["input_ids"]

        ids, labels = [], []
        for seg_ids, train in zip(encoded, trainable):
            if train:
                seg_ids = seg_ids + [tokenizer.eos_token_id]
                labels += seg_ids
            else:
                labels += [-100] * len(seg_ids)
            ids += seg_ids

        all_ids.append(ids[:max_length])
        all_labels.append(labels[:max_length])

    return {"input_ids": all_ids, "labels": all_labels}

def has_response_tokens(example):
    """
    Drop conversations where truncation left no assistant token to learn from.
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
    Generate a reply for each sample instruction and print only the reply.
    """
    was_training = model.training
    model.eval()
    eos = model.tokenizer.eos_token
    print("\n" + "=" * 60)
    for instruction in SAMPLE_INSTRUCTIONS:
        prompt = build_prompt([{"role": "user", "content": instruction}], eos)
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
        response = text[len(prompt):].replace(eos, "").strip()
        print(f"### User: {instruction}\n### Assistant: {response}\n" + "-" * 60)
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
    model.tokenizer.pad_token = model.tokenizer.eos_token
    count_parameters(model)

    max_length = min(MAX_LENGTH, model.config.seq_length)

    # Fast tokenizer for preprocessing: same GPT-2 vocabulary and ids as the model's tokenizer,
    # much faster on ~1M conversations.
    fast_tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    # ----------------------------
    # Load and Tokenize Chat Dataset
    # ----------------------------

    print(f"Loading dataset {DATASET_ID} ({DATASET_CONFIG})...")
    dataset = load_dataset(DATASET_ID, DATASET_CONFIG)
    train_raw = dataset["train"]
    eval_raw = dataset["test"]

    if EXCLUDE_SOURCES:
        excluded = set(EXCLUDE_SOURCES)
        train_raw = train_raw.filter(lambda s: s not in excluded, input_columns="source", num_proc=DATASET_NUM_PROC)
        eval_raw = eval_raw.filter(lambda s: s not in excluded, input_columns="source", num_proc=DATASET_NUM_PROC)

    eval_raw = eval_raw.shuffle(seed=SEED).select(range(min(EVAL_MAX_EXAMPLES, len(eval_raw))))

    tokenize_kwargs = {"tokenizer": fast_tokenizer, "max_length": max_length}
    train_ds = train_raw.map(
        tokenize_conversations, batched=True, fn_kwargs=tokenize_kwargs,
        remove_columns=train_raw.column_names, num_proc=DATASET_NUM_PROC, desc="Tokenizing train",
    ).filter(has_response_tokens, num_proc=DATASET_NUM_PROC, desc="Filtering train")
    eval_ds = eval_raw.map(
        tokenize_conversations, batched=True, fn_kwargs=tokenize_kwargs,
        remove_columns=eval_raw.column_names, desc="Tokenizing eval",
    ).filter(has_response_tokens, desc="Filtering eval")
    print(f"Train conversations: {len(train_ds):,} | Eval conversations: {len(eval_ds):,}")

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
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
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
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=InstructCollator(model.tokenizer.eos_token_id),
        callbacks=[SampleGenerationCallback()],
    )

    print("Starting instruction fine-tuning...")
    trainer.train()

    # ----------------------------
    # Save the best model (config.json + model.safetensors, same layout as the base repo)
    # ----------------------------

    if trainer.is_world_process_zero():
        print(f"Best checkpoint: {trainer.state.best_model_checkpoint} (eval_loss={trainer.state.best_metric})")
        print(f"Saving best model to {OUTPUT_DIR}/final...")
        model.save_pretrained(f"{OUTPUT_DIR}/final", safe_serialization=True)
        model.tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")

        if PUSH_TO_HUB:
            print(f"Pushing to {HUB_REPO_ID}...")
            model.push_to_hub(HUB_REPO_ID, safe_serialization=True)
            model.tokenizer.push_to_hub(HUB_REPO_ID)

    print("Fine-tuning complete.")

# ----------------------------
# Entry Point
# ----------------------------

if __name__ == "__main__":
    print("CUDA Available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU Name:", torch.cuda.get_device_name(0))
    main()
