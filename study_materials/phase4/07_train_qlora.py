import torch

from datasets import load_dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    set_seed
)

from peft import (
    LoraConfig,
    prepare_model_for_kbit_training
)

from transformers.trainer_utils import get_last_checkpoint

from trl import (
    SFTConfig,
    SFTTrainer
)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

OUTPUT_DIR = "outputs/qlora"

set_seed(42)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU required for this lab.")

use_bf16 = torch.cuda.is_bf16_supported()

dtype = (
    torch.bfloat16
    if use_bf16
    else torch.float16
)

# Load the original tokenizer.
tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID
)

# Provide a padding token if needed.
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Configure 4-bit storage of the base weights.
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=dtype
)

# Load the model directly onto the GPU
# using quantized weights.
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    dtype=dtype,
    device_map={"": 0},
    use_kernels=False
)

model.config.use_cache = False

# Prepare the frozen quantized model
# for LoRA training.
model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True
)

# Load the datasets from Lab 2.
dataset = load_dataset(
    "json",
    data_files={
        "train": "data/train.jsonl",
        "validation": "data/validation.jsonl"
    }
)

# Configure which adapter parameters
# should be introduced into the model.
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type="CAUSAL_LM"
)

# Configure how the training should run.
training_config = SFTConfig(

    output_dir=OUTPUT_DIR,

    # How many times to process the dataset.
    num_train_epochs=5,

    # Keep individual GPU batches small.
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,

    # Accumulate four micro-batches before
    # updating the trainable parameters.
    gradient_accumulation_steps=4,

    # Size of parameter adjustments.
    learning_rate=2e-4,

    # Warmup and gradual learning rate decay.
    warmup_steps=6,
    lr_scheduler_type="cosine",

    # Limit memory required for each sequence.
    max_length=256,

    # Calculate training loss on answers,
    # not on the user prompts.
    completion_only_loss=True,

    # Use the supported mixed precision.
    bf16=use_bf16,
    fp16=not use_bf16,

    # Trade additional computation for
    # lower activation memory requirements.
    gradient_checkpointing=True,

    # Report training progress.
    logging_steps=5,

    # Evaluate and save after each epoch.
    eval_strategy="epoch",
    save_strategy="epoch",

    # Keep the checkpoint with lowest eval loss.
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,

    save_total_limit=2,

    # Do not require external tracking services.
    report_to="none",

    seed=42
)

# Combine the model, tokenizer, datasets,
# training configuration and LoRA configuration.
trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    args=training_config,
    train_dataset=dataset["train"],
    eval_dataset=dataset["validation"],
    peft_config=lora_config
)

# Verify that only the adapters are trainable.
trainer.model.print_trainable_parameters()

# Reset GPU memory tracking.
torch.cuda.reset_peak_memory_stats()

# Start supervised fine-tuning.
resume_checkpoint = get_last_checkpoint(OUTPUT_DIR)

if resume_checkpoint is not None:
    print(f"Resuming training from {resume_checkpoint}")

trainer.train(resume_from_checkpoint=resume_checkpoint)

# Print peak allocated VRAM during training.
print(
    "\nPeak training VRAM:",
    f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GiB"
)

# Save the selected trained adapter.
trainer.save_model(f"{OUTPUT_DIR}/final")

# Save the tokenizer so the same formatting
# can be reproduced during inference.
tokenizer.save_pretrained(f"{OUTPUT_DIR}/final")

# Save the loss history for later analysis.
trainer.state.save_to_json(
    f"{OUTPUT_DIR}/trainer_state.json"
)

print("\nTraining complete.")